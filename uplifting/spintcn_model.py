"""
SpinTCN — Physics-feature TCN for table tennis spin estimation.

Pipeline:
    r_world (B, T, 3)
        ↓  [optional] Savitzky-Golay smoothing on positions
        ↓  Feature Engineering (no learnable params)
    v[t]     = (r[t+1] - r[t]) / dt             (B, T-1, 3)
    a_num[t] = (r[t+1] - 2r[t] + r[t-1]) / dt² (B, T-2, 3)
    a_drag   = -k_drag * |v_mid| * v_mid
    a_res    = a_num - g - a_drag                (B, T-2, 3)
               ≈ k_magnus * (ω × v)  — encodes spin directly
    features = cat([a_res, v_mid], dim=-1)       (B, T-2, 6)
               given a_res ≈ k*(ω×v) and v_mid, model can infer ω
        ↓  Non-causal dilated TCN
    (B, hidden, T-2)
        ↓  Masked global average pooling
    (B, hidden)
        ↓  MLP head
    ω (B, 3)  — normalised spin in ball-local frame
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Physical constants ────────────────────────────────────────────────────────
_BALL_MASS   = 0.0027
_BALL_RADIUS = 0.02
_BALL_AREA   = torch.pi * _BALL_RADIUS ** 2
_AIR_DENSITY = 1.2
_C_DRAG      = 0.40
_K_DRAG      = _C_DRAG * _AIR_DENSITY * _BALL_AREA / (2.0 * _BALL_MASS)
_GRAVITY     = torch.tensor([0.0, 0.0, -9.81])


# ─────────────────────────────────────────────────────────────────────────────

class _TCNResBlock(nn.Module):
    """Non-causal dilated residual block with GroupNorm + GELU."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2  # symmetric → non-causal, same-length output
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=pad)
        self.norm1 = nn.GroupNorm(1, channels)   # LayerNorm over channel dim
        self.norm2 = nn.GroupNorm(1, channels)
        self.drop  = nn.Dropout(dropout)
        self.act   = nn.GELU()

        nn.init.xavier_uniform_(self.conv1.weight); nn.init.zeros_(self.conv1.bias)
        nn.init.xavier_uniform_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T)"""
        res = x
        x = self.act(self.norm1(self.conv1(x)))
        x = self.drop(x)
        x = self.norm2(self.conv2(x))
        return self.act(x + res)


# ─────────────────────────────────────────────────────────────────────────────

class SpinTCN(nn.Module):
    """TCN spin estimator using physics residual acceleration as input features.

    Args:
        hidden   (int)  : channel width of the TCN.
        n_blocks (int)  : number of dilated residual blocks.
                          Dilation doubles each block → receptive field = 2^n_blocks frames.
        dropout  (float): dropout probability.
        smooth   (bool) : if True, apply Savitzky-Golay smoothing (window=5, poly=2)
                          to positions before computing the residual acceleration.
                          Reduces finite-difference noise at low fps.
    """

    # Savitzky-Golay coefficients for window=5, poly=2, deriv=0 (smoothing)
    # Coefficients: [-3, 12, 17, 12, -3] / 35
    _SG_KERNEL = torch.tensor([-3., 12., 17., 12., -3.]) / 35.0

    def __init__(self, hidden: int = 64, n_blocks: int = 6, dropout: float = 0.1,
                 smooth: bool = False, use_attn_pool: bool = False,
                 use_residual: bool = False):
        super().__init__()
        self.hidden = hidden
        self.smooth = smooth
        self.use_attn_pool = use_attn_pool
        self.use_residual  = use_residual

        # Register SG kernel as buffer (moves to device with model, not a parameter)
        self.register_buffer('sg_kernel', self._SG_KERNEL.view(1, 1, 5))

        # Input projection: 6 (a_res + v_mid channels) → hidden
        self.input_proj = nn.Sequential(
            nn.Conv1d(6, hidden, kernel_size=1),
            nn.GELU(),
        )
        nn.init.xavier_uniform_(self.input_proj[0].weight)
        nn.init.zeros_(self.input_proj[0].bias)

        # Dilated TCN stack: dilation = 1, 2, 4, 8, …
        self.blocks = nn.ModuleList([
            _TCNResBlock(hidden, kernel_size=3, dilation=2 ** i, dropout=dropout)
            for i in range(n_blocks)
        ])

        # Attention pooling: học trọng số cho từng frame
        # Frame noisy (fps thấp, gần bounce) → tự động nhận score thấp
        if use_attn_pool:
            self.attn_proj = nn.Conv1d(hidden, 1, kernel_size=1)
            nn.init.xavier_uniform_(self.attn_proj.weight)
            nn.init.zeros_(self.attn_proj.bias)

        # MLP head: (hidden [+ 3 if residual]) → hidden → 3
        # When use_residual=True, ω_approx (3D) is concatenated to pooled features
        head_in = hidden + 3 if use_residual else hidden
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        nn.init.xavier_uniform_(self.head[0].weight); nn.init.zeros_(self.head[0].bias)
        nn.init.xavier_uniform_(self.head[2].weight); nn.init.zeros_(self.head[2].bias)

    # ── Savitzky-Golay position smoothing ─────────────────────────────────────
    def _smooth_positions(self, r_world: torch.Tensor, mask_bin: torch.Tensor) -> torch.Tensor:
        """Apply SG filter (window=5, poly=2) per spatial axis, only on valid frames.

        Args:
            r_world  : (B, T, 3)
            mask_bin : (B, T) binary 0/1

        Returns:
            r_smooth : (B, T, 3)  — padding positions left as zero
        """
        B, T, _ = r_world.shape
        # Zero-out padding before filtering so they don't bleed into valid frames
        r = r_world * mask_bin.unsqueeze(-1)          # (B, T, 3)

        # Conv1d expects (N, C_in, L); treat each spatial axis as a channel
        r_t = r.permute(0, 2, 1)                      # (B, 3, T)

        # Expand kernel to apply same weights to all 3 channels simultaneously
        k = self.sg_kernel.expand(3, 1, -1)           # (3, 1, 5)
        # Reflect-pad by 2 on each side so output length == T
        r_pad = F.pad(r_t, (2, 2), mode='reflect')    # (B, 3, T+4)
        r_smooth = F.conv1d(r_pad, k, groups=3)       # (B, 3, T)

        # Re-zero padding positions (smoothing can leak into them via reflect pad)
        r_smooth = r_smooth * mask_bin.unsqueeze(1)   # (B, 3, T)
        return r_smooth.permute(0, 2, 1)              # (B, T, 3)

    # ── Physics feature computation ───────────────────────────────────────────
    @staticmethod
    def compute_a_residual(
        r_world: torch.Tensor,
        mask: torch.Tensor,
        times: torch.Tensor,
    ):
        """Compute physics residual acceleration.

        a_res = a_num - g - a_drag
              ≈ k_magnus * (ω × v)

        Args:
            r_world : (B, T, 3)
            mask    : (B, T)  binary 0/1
            times   : (B, T)

        Returns:
            a_res  : (B, T-2, 3)
            v_mid  : (B, T-2, 3)
            valid  : (B, T-2)  bool — True where all 3 neighbours are valid
        """
        grav   = _GRAVITY.to(r_world.device, dtype=r_world.dtype)
        k_drag = _K_DRAG

        # Numerical acceleration via central finite difference of positions
        dt_left  = (times[:, 1:-1] - times[:, :-2]).clamp(min=1e-6)        # (B, T-2)
        dt_right = (times[:, 2:]   - times[:, 1:-1]).clamp(min=1e-6)
        dt_mid   = ((dt_left + dt_right) / 2).unsqueeze(-1)                 # (B, T-2, 1)
        a_num    = (r_world[:, 2:] - 2 * r_world[:, 1:-1] + r_world[:, :-2]) / (dt_mid ** 2)

        # Velocity via forward finite difference; mid-frame average
        dt_fwd = (times[:, 1:] - times[:, :-1]).clamp(min=1e-6).unsqueeze(-1)
        v_fwd  = (r_world[:, 1:] - r_world[:, :-1]) / dt_fwd               # (B, T-1, 3)
        v_mid  = (v_fwd[:, :-1] + v_fwd[:, 1:]) / 2                        # (B, T-2, 3)

        # Drag acceleration
        a_drag = -k_drag * torch.norm(v_mid, dim=-1, keepdim=True) * v_mid  # (B, T-2, 3)

        a_res = a_num - grav.reshape(1, 1, 3) - a_drag                      # (B, T-2, 3)

        # Valid mask: all three neighbouring frames must be real (not padding)
        valid = mask[:, :-2].bool() & mask[:, 1:-1].bool() & mask[:, 2:].bool()  # (B, T-2)
        return a_res, v_mid, valid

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
            mask    : (B, T)  0/1 binary  OR  additive (-inf/0) format
            times   : (B, T)  timestamps in seconds

        Returns:
            rot : (B, 3)  predicted spin, normalised (divide by _ROT_SCALE to recover rad/s)
        """
        # Normalise mask to binary 0/1 (SpinTCN does not use attention)
        if mask.max() == 0 and mask.min() < -1e8:
            mask_bin = (mask > -1e8).float()
        else:
            mask_bin = mask.float()

        # ── [optional] Smooth positions to reduce finite-difference noise ─────
        if self.smooth:
            r_world = self._smooth_positions(r_world, mask_bin)

        # ── Step 1-3: physics residual features ──────────────────────────────
        a_res, v_mid, valid = self.compute_a_residual(r_world, mask_bin, times)

        # Zero padding positions so they contribute nothing to pooling
        valid_f = valid.unsqueeze(-1).float()                               # (B, T-2, 1)
        a_res = a_res * valid_f
        v_mid = v_mid * valid_f

        # Concatenate a_res and v_mid → 6-channel input
        # a_res ≈ k*(ω×v), v_mid = v  → together allow inferring ω directly
        features = torch.cat([a_res, v_mid], dim=-1)                        # (B, T-2, 6)

        # ── Step 4: TCN  (B, 6, T-2) → (B, hidden, T-2) ─────────────────────
        x = self.input_proj(features.permute(0, 2, 1))                      # (B, hidden, T-2)
        for block in self.blocks:
            x = block(x)

        # ── Step 5: pooling → (B, hidden) ─────────────────────────────────────
        if self.use_attn_pool:
            # Learned score per frame; softmax masks out padding with -inf
            score  = self.attn_proj(x)                                       # (B, 1, T-2)
            score  = score.masked_fill(~valid.unsqueeze(1), -1e9)
            weight = torch.softmax(score, dim=-1)                            # (B, 1, T-2)
            pooled = (x * weight).sum(dim=-1)                               # (B, hidden)
        else:
            w      = valid.float().unsqueeze(1)                              # (B, 1, T-2)
            n      = w.sum(dim=-1).clamp(min=1.0)                           # (B, 1)
            pooled = (x * w).sum(dim=-1) / n                                # (B, hidden)

        # ── [optional] Residual: append ω_approx from cross-product estimate ──
        if self.use_residual:
            # From Magnus: a_res ≈ k*(ω×v)  →  v×a_res ≈ k*|v|²*ω_perp
            # ω_approx_raw [1/s] = (v_mid × a_res) / |v_mid|²
            cross    = torch.linalg.cross(v_mid, a_res, dim=-1)             # (B, T-2, 3)
            vmid_sq  = (v_mid * v_mid).sum(dim=-1, keepdim=True).clamp(min=1e-4)  # (B, T-2, 1)
            w_res    = valid.float().unsqueeze(-1)                           # (B, T-2, 1)
            n_res    = w_res.sum(dim=1).clamp(min=1.0)                      # (B, 1)
            omega_approx = ((cross / vmid_sq) * w_res).sum(dim=1) / n_res  # (B, 3) in 1/s
            # Normalise to same scale as model output (÷ ROT_SCALE=300)
            omega_approx = (omega_approx / 300.0).clamp(-5.0, 5.0)
            pooled = torch.cat([pooled, omega_approx], dim=-1)              # (B, hidden+3)

        return self.head(pooled)                                             # (B, 3)


# ── Size configs ──────────────────────────────────────────────────────────────
# small : hidden=32,  n_blocks=4
# base  : hidden=64,  n_blocks=6
# large : hidden=128, n_blocks=8
# huge  : hidden=256, n_blocks=10

def get_spintcn(size: str = 'base', dropout: float = 0.1, smooth: bool = False,
                use_attn_pool: bool = False, use_residual: bool = False) -> SpinTCN:
    configs = {
        'small': dict(hidden=32,  n_blocks=4),
        'base' : dict(hidden=64,  n_blocks=6),
        'large': dict(hidden=128, n_blocks=8),
        'huge' : dict(hidden=256, n_blocks=10),
    }
    if size not in configs:
        raise ValueError(f'Unknown SpinTCN size "{size}". Choose from {list(configs.keys())}')
    return SpinTCN(**configs[size], dropout=dropout, smooth=smooth,
                   use_attn_pool=use_attn_pool, use_residual=use_residual)


if __name__ == '__main__':
    for sz in ['small', 'base']:
        for ap in [False, True]:
            m = get_spintcn(sz, smooth=True, use_attn_pool=ap)
            n_params = sum(p.numel() for p in m.parameters())
            r   = torch.randn(4, 50, 3)
            msk = torch.ones(4, 50)
            t   = torch.cumsum(torch.full((4, 50), 1/50), dim=1)
            out = m(r, msk, t)
            print(f'size={sz:6s}  attn_pool={ap}  params={n_params:>8,}  output={out.shape}')
