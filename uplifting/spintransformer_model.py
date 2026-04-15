"""
SpinTransformer — Physics-feature Transformer Encoder for table tennis spin estimation.

Pipeline:
    r_world (B, T, 3)
        ↓  [optional] Savitzky-Golay smoothing on positions
        ↓  Feature Engineering (same as SpinTCN — no learnable params)
    features = cat([a_res, v_mid], dim=-1)   (B, T-2, 6)
        ↓  Linear input projection
    (B, T-2, d_model)
        ↓  Time-based sinusoidal positional encoding (uses actual timestamps)
        ↓  Transformer Encoder (Pre-LN, multi-head self-attention + FFN)
    (B, T-2, d_model)
        ↓  Learned attention pooling (masked — ignores padding frames)
    (B, d_model)
        ↓  MLP head
    ω (B, 3)  — normalised spin in ball-local frame
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from uplifting.spintcn_model import SpinTCN, _K_DRAG, _GRAVITY


# ─────────────────────────────────────────────────────────────────────────────

class SpinTransformer(nn.Module):
    """Transformer-based spin estimator using physics residual acceleration features.

    Args:
        d_model        (int)  : embedding / hidden dimension (must be divisible by nhead).
        nhead          (int)  : number of attention heads.
        num_layers     (int)  : number of TransformerEncoder layers.
        dim_feedforward(int)  : inner dimension of the FFN in each encoder layer.
        dropout        (float): dropout probability.
        smooth         (bool) : apply Savitzky-Golay smoothing before feature extraction.
        use_residual   (bool) : if True, append physics ω_approx to pooled features
                                before the MLP head (same as SpinTCN residual option).
    """

    # Savitzky-Golay coefficients — window=5, poly=2, deriv=0 (smoothing)
    _SG_KERNEL = torch.tensor([-3., 12., 17., 12., -3.]) / 35.0

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        smooth: bool = False,
        use_residual: bool = False,
    ):
        super().__init__()
        self.d_model      = d_model
        self.smooth       = smooth
        self.use_residual = use_residual

        self.register_buffer('sg_kernel', self._SG_KERNEL.view(1, 1, 5))

        # Input projection: 6 physics features → d_model
        self.input_proj = nn.Linear(6, d_model)
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.zeros_(self.input_proj.bias)

        # Transformer Encoder (Pre-LN for training stability, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,    # Pre-LN
            activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,  # avoid warning for variable-length seqs
        )

        # Learned attention pooling: score each frame → weighted sum
        self.attn_pool = nn.Linear(d_model, 1)
        nn.init.xavier_uniform_(self.attn_pool.weight)
        nn.init.zeros_(self.attn_pool.bias)

        # MLP head: (d_model [+ 3 if residual]) → d_model → 3
        head_in = d_model + 3 if use_residual else d_model
        self.head = nn.Sequential(
            nn.Linear(head_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )
        nn.init.xavier_uniform_(self.head[0].weight); nn.init.zeros_(self.head[0].bias)
        nn.init.xavier_uniform_(self.head[2].weight); nn.init.zeros_(self.head[2].bias)

    # ── Positional encoding using actual timestamps ───────────────────────────
    def _time_pe(self, times: torch.Tensor) -> torch.Tensor:
        """Sinusoidal encoding keyed on actual timestamps (not position indices).

        Args:
            times : (B, T) timestamps in seconds

        Returns:
            pe : (B, T, d_model)
        """
        half = self.d_model // 2
        i = torch.arange(half, device=times.device, dtype=times.dtype)
        div_term = torch.exp(i * (-math.log(10000.0) / half))          # (half,)
        t = times.unsqueeze(-1)                                          # (B, T, 1)
        pe = torch.zeros(*times.shape, self.d_model,
                         device=times.device, dtype=times.dtype)         # (B, T, d_model)
        pe[..., 0::2] = torch.sin(t * div_term)
        pe[..., 1::2] = torch.cos(t * div_term)
        return pe

    # ── Savitzky-Golay position smoothing (identical to SpinTCN) ─────────────
    def _smooth_positions(self, r_world: torch.Tensor, mask_bin: torch.Tensor) -> torch.Tensor:
        r = r_world * mask_bin.unsqueeze(-1)
        r_t = r.permute(0, 2, 1)                                         # (B, 3, T)
        k = self.sg_kernel.expand(3, 1, -1)                              # (3, 1, 5)
        r_pad = F.pad(r_t, (2, 2), mode='reflect')
        r_smooth = F.conv1d(r_pad, k, groups=3)
        r_smooth = r_smooth * mask_bin.unsqueeze(1)
        return r_smooth.permute(0, 2, 1)

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(
        self,
        r_world: torch.Tensor,
        mask: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            r_world : (B, T, 3)  3D positions in metres
            mask    : (B, T)  binary 0/1 OR additive (-inf/0)
            times   : (B, T)  timestamps in seconds

        Returns:
            rot : (B, 3)  predicted spin (normalised by ROT_SCALE)
        """
        # Normalise mask to binary
        if mask.max() == 0 and mask.min() < -1e8:
            mask_bin = (mask > -1e8).float()
        else:
            mask_bin = mask.float()

        if self.smooth:
            r_world = self._smooth_positions(r_world, mask_bin)

        # ── Physics features (reuse SpinTCN static method) ───────────────────
        a_res, v_mid, valid = SpinTCN.compute_a_residual(r_world, mask_bin, times)

        valid_f = valid.unsqueeze(-1).float()
        a_res   = a_res * valid_f
        v_mid   = v_mid * valid_f

        features = torch.cat([a_res, v_mid], dim=-1)                    # (B, T-2, 6)

        # ── Input projection + time-based positional encoding ─────────────────
        x = self.input_proj(features)                                    # (B, T-2, d_model)
        times_mid = times[:, 1:-1]                                       # (B, T-2)
        x = x + self._time_pe(times_mid)                                 # (B, T-2, d_model)

        # ── Transformer Encoder ───────────────────────────────────────────────
        # key_padding_mask: True = positions to IGNORE (PyTorch convention)
        key_padding_mask = ~valid                                         # (B, T-2) bool
        x = self.transformer(x, src_key_padding_mask=key_padding_mask)  # (B, T-2, d_model)

        # ── Learned attention pooling ─────────────────────────────────────────
        score  = self.attn_pool(x).squeeze(-1)                           # (B, T-2)
        score  = score.masked_fill(~valid, -1e9)
        weight = torch.softmax(score, dim=-1).unsqueeze(-1)              # (B, T-2, 1)
        pooled = (x * weight).sum(dim=1)                                 # (B, d_model)

        # ── [optional] Physics residual: append ω_approx ─────────────────────
        if self.use_residual:
            cross        = torch.linalg.cross(v_mid, a_res, dim=-1)     # (B, T-2, 3)
            vmid_sq      = (v_mid * v_mid).sum(-1, keepdim=True).clamp(min=1e-4)
            w_res        = valid.float().unsqueeze(-1)
            n_res        = w_res.sum(1).clamp(min=1.0)
            omega_approx = ((cross / vmid_sq) * w_res).sum(1) / n_res   # (B, 3)
            omega_approx = (omega_approx / 300.0).clamp(-5.0, 5.0)
            pooled       = torch.cat([pooled, omega_approx], dim=-1)    # (B, d_model+3)

        return self.head(pooled)                                         # (B, 3)


# ── Size configs ──────────────────────────────────────────────────────────────
# small : d_model=64,  nhead=4, num_layers=3, dim_feedforward=256
# base  : d_model=128, nhead=8, num_layers=4, dim_feedforward=512
# large : d_model=256, nhead=8, num_layers=6, dim_feedforward=1024

def get_spintransformer(
    size: str = 'base',
    dropout: float = 0.1,
    smooth: bool = False,
    use_residual: bool = False,
) -> SpinTransformer:
    configs = {
        'small': dict(d_model=64,  nhead=4, num_layers=3, dim_feedforward=256),
        'base' : dict(d_model=128, nhead=8, num_layers=4, dim_feedforward=512),
        'large': dict(d_model=256, nhead=8, num_layers=6, dim_feedforward=1024),
    }
    if size not in configs:
        raise ValueError(f'Unknown SpinTransformer size "{size}". Choose from {list(configs.keys())}')
    return SpinTransformer(
        **configs[size],
        dropout=dropout,
        smooth=smooth,
        use_residual=use_residual,
    )


if __name__ == '__main__':
    for sz in ['small', 'base']:
        m = get_spintransformer(sz, smooth=True, use_residual=True)
        n_params = sum(p.numel() for p in m.parameters())
        r   = torch.randn(4, 50, 3)
        msk = torch.ones(4, 50)
        t   = torch.cumsum(torch.full((4, 50), 1/240), dim=1)
        out = m(r, msk, t)
        print(f'size={sz:6s}  params={n_params:>8,}  output={out.shape}')
