import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from uplifting.transformations import get_transforms, UnNormalizeImgCoords         
from uplifting.helper import SummaryWriter, seed_worker, binary_metrics, update_ema, create_confusion_matrix, transform_rotationaxes, inversetransform_rotationaxes, save_model, WIDTH, HEIGHT, world2cam, cam2img
from uplifting.data import TableTennisDataset, RealInferenceDataset, TOPSPIN_CLASS, BACKSPIN_CLASS
from uplifting.model import get_model
from uplifting.config import TrainConfig
import random

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Table tennis ball physical constants ──────────────────────────────────────
_BALL_MASS   = 0.0027                            # kg
_BALL_RADIUS = 0.02                              # m
_BALL_AREA   = torch.pi * _BALL_RADIUS ** 2      # m²  (~0.001257)
_AIR_DENSITY = 1.2                               # kg/m³
_C_DRAG      = 0.40                              # drag coefficient
_C_LIFT      = 0.40                              # Magnus lift coefficient
_GRAVITY     = torch.tensor([0.0, 0.0, -9.81])  # m/s²  (z = up)
_ROT_SCALE   = 300.0  # rad/s normalisation — ground truth is in this range


def physics_loss(r_world: torch.Tensor, pred_rotation: torch.Tensor,
                 mask: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """
    Kiểm tra xem spin dự đoán có phù hợp với quỹ đạo quan sát không,
    dựa trên phương trình chuyển động của bóng:

        a = g  +  a_drag  +  a_magnus
        a_drag   = -(C_D * rho * A / 2m) * |v| * v
        a_magnus =  (C_L * rho * A / 2m) * (omega × v)

    Loss = MSE giữa gia tốc số (từ vị trí) và gia tốc vật lý (từ spin dự đoán).

    Args:
        r_world      : (B, T, 3)  vị trí 3D (meters)
        pred_rotation: (B, 3)     spin vector dự đoán omega (rad/s)
        mask         : (B, T)     1 = frame hợp lệ, 0 = padding
        times        : (B, T)     timestamps (seconds)
    """
    B, T, _ = r_world.shape
    if T < 3:
        return torch.tensor(0.0, device=r_world.device)

    k_drag  = _C_DRAG * _AIR_DENSITY * _BALL_AREA / (2.0 * _BALL_MASS)  # scalar
    k_magnus = _C_LIFT * _AIR_DENSITY * _BALL_AREA / (2.0 * _BALL_MASS)  # scalar
    grav = _GRAVITY.to(r_world.device, dtype=r_world.dtype)  # (3,)

    # ── Gia tốc số từ công thức sai phân bậc 2 ──────────────────────────────
    # a(t) ≈ [r(t+1) - 2r(t) + r(t-1)] / dt²
    dt_left  = (times[:, 1:-1] - times[:, :-2]).clamp(min=1e-6)   # (B, T-2)
    dt_right = (times[:, 2:]   - times[:, 1:-1]).clamp(min=1e-6)  # (B, T-2)
    dt_mid   = ((dt_left + dt_right) / 2).unsqueeze(-1)            # (B, T-2, 1)
    a_num = (r_world[:, 2:] - 2 * r_world[:, 1:-1] + r_world[:, :-2]) / (dt_mid ** 2)
    # (B, T-2, 3)

    # ── Vận tốc tại các frame giữa (forward difference) ────────────────────
    dt_fwd = (times[:, 1:] - times[:, :-1]).clamp(min=1e-6).unsqueeze(-1)  # (B, T-1, 1)
    v_fwd  = (r_world[:, 1:] - r_world[:, :-1]) / dt_fwd                   # (B, T-1, 3)
    v_mid  = (v_fwd[:, :-1] + v_fwd[:, 1:]) / 2                            # (B, T-2, 3)

    # ── Gia tốc vật lý từ spin dự đoán ─────────────────────────────────────
    v_speed = torch.norm(v_mid, dim=-1, keepdim=True)                       # (B, T-2, 1)
    a_drag  = -k_drag  * v_speed * v_mid                                    # (B, T-2, 3)

    omega = pred_rotation.unsqueeze(1).expand(-1, T - 2, -1)               # (B, T-2, 3)
    a_magnus = k_magnus * torch.linalg.cross(omega, v_mid)                  # (B, T-2, 3)

    a_phys = grav.reshape(1, 1, 3) + a_drag + a_magnus                     # (B, T-2, 3)

    # ── Chỉ tính loss trên các frame mà CẢ 3 frames láng giềng đều hợp lệ ──
    valid = mask[:, :-2].bool() & mask[:, 1:-1].bool() & mask[:, 2:].bool()  # (B, T-2)
    n_valid = valid.sum() * 3 + 1e-8

    residual = a_num - a_phys                                               # (B, T-2, 3)

    # Normalise by the variance of the observed acceleration so the loss is
    # a dimensionless relative error: 0 = perfect, ~1 = random baseline.
    # This prevents the (m/s²)² units from overwhelming loss_sup.
    a_var = (a_num.detach() ** 2 * valid.unsqueeze(-1)).sum() / n_valid + 1e-6
    loss = (residual ** 2 * valid.unsqueeze(-1)).sum() / n_valid / a_var
    return loss


def train(model, model_ema, trainset, optimizer, writer, epoch, num_epochs, device, config):
    loss_fn = lambda angle, pred_angle: torch.mean(torch.sqrt(torch.sum((angle - pred_angle) ** 2, dim=1) + 1e-8))
    lambda_phys = 0.4
    model.train()

    total_sup = 0.0
    total_phys = 0.0
    n_batches = 0
    total_batches = len(trainset)

    for index, data in enumerate(trainset):
        r_img, table_img, mask, r_world, rotation, times, hits, __, __ = data
        mask, rotation = mask.to(device), rotation.to(device)
        r_world, times = r_world.to(device), times.to(device)

        # Convert GT rotation to ball-local frame (x=flight dir, y=horiz perp, z=up).
        # Without this, left_to_right and right_to_left trajectories have opposite
        # rotation signs in world coords → contradictory labels → model can't learn sign.
        rotation_local = transform_rotationaxes(rotation, r_world)
        rotation_n = rotation_local / _ROT_SCALE  # normalise to ~[-1, 1]

        optimizer.zero_grad()
        pred_rotation = model(r_world, mask, times)  # predicts in local frame, normalised

        loss_sup  = loss_fn(rotation_n, pred_rotation)
        # Physics loss needs world-frame omega → invert the local→world transform
        pred_world = inversetransform_rotationaxes(pred_rotation * _ROT_SCALE, r_world)
        loss_phys = physics_loss(r_world, pred_world, mask, times)
        loss      = loss_sup + lambda_phys * loss_phys

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model_ema = update_ema(model, model_ema, alpha=config.ema_decay)

        total_sup  += loss_sup.item()
        total_phys += loss_phys.item()
        n_batches  += 1

        pct = (index + 1) / total_batches * 100
        print(f"\r  [{epoch+1}/{num_epochs}] Training {pct:5.1f}% "
              f"| sup={total_sup/n_batches:.4f} phys={total_phys/n_batches:.4f}",
              end='', flush=True)

    print()  # newline after progress bar
    avg_sup  = total_sup  / max(n_batches, 1)
    avg_phys = total_phys / max(n_batches, 1)
    return model_ema, avg_sup, avg_phys


def validate(model, valloader, device):
    loss_fn = lambda angle, pred_angle: torch.mean(torch.sqrt(torch.sum((angle - pred_angle) ** 2, dim=1) + 1e-8))
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for data in valloader:
            r_img, table_img, mask, r_world, rotation, times, hits, __, __ = data
            mask, rotation = mask.to(device), rotation.to(device)
            r_world, times = r_world.to(device), times.to(device)
            rotation_local = transform_rotationaxes(rotation, r_world)
            rotation_n = rotation_local / _ROT_SCALE
            pred_rotation = model(r_world, mask, times)
            loss = loss_fn(rotation_n, pred_rotation)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def plot_losses(train_sup, train_phys, val_losses, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_sup) + 1)
    ax1.plot(epochs, train_sup, label='train (sup)')
    ax1.plot(epochs, val_losses, label='val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Supervision Loss')
    ax1.legend()
    ax2.plot(epochs, train_phys, label='physics', color='tab:orange')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Physics Loss')
    ax2.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Loss curve saved to {save_path}")


torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
g=torch.Generator()
g.manual_seed(42)
model_name = "singlestage3d"
model_size = "base"  # tăng từ small (dim=32) → base (dim=64)
config = TrainConfig(lr=3e-4, name=model_name, size=model_size, debug=True, folder="test")
config.blur_strength = 0.4

model = get_model(model_name, model_size).to(device)
model_ema = get_model(model_name, model_size).to(device)

# Resume từ best checkpoint của lần train trước nếu có
_resume_ckpt = os.path.join('physic_checkpoints', f'{model_name}_base', 'best.pth')
if os.path.exists(_resume_ckpt):
    _ckpt = torch.load(_resume_ckpt, map_location=device)
    try:
        model.load_state_dict(_ckpt['model_state_dict'])
        model_ema.load_state_dict(_ckpt['model_ema_state_dict'])
        print(f"Resumed weights from {_resume_ckpt} (epoch {_ckpt['epoch']})")
    except Exception:
        print("Cannot load checkpoint (size mismatch for medium model) — starting fresh")

trainset=TableTennisDataset("train", transforms=get_transforms(config, "train"))

sample=trainset[0]
r_img, table_img,mask, r_world, rotation, times, bounces,Mint, Mext=sample
print("mask:", mask.shape)
print("r_world:", r_world.shape)
print("rotation:", rotation.shape)
print("times:", times.shape)
print("bounces:", bounces.shape)
print("Mint:", Mint.shape)
print("Mext:", Mext.shape)
valset=TableTennisDataset("val", transforms=get_transforms(config, "val"))
# Kiểm tra dataset
print(f"Trainset size: {len(trainset)}")
print(f"Valset size: {len(valset)}")

trainloader = torch.utils.data.DataLoader(trainset, batch_size=32, shuffle=True, num_workers=0)
valloader   = torch.utils.data.DataLoader(valset,   batch_size=32, shuffle=False, num_workers=0)
optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
# Linear warmup for 10 epochs then cosine decay — prevents Adam's 1st-epoch gradient burn-in
_warmup_epochs = 10
scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=1e-2, end_factor=1.0, total_iters=_warmup_epochs)
scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[_warmup_epochs])

checkpoint_dir = os.path.join('physic_checkpoints', f'{model_name}_{model_size}')
os.makedirs(checkpoint_dir, exist_ok=True)
print(f"Checkpoints will be saved to: {checkpoint_dir}")

# Early stopping settings
patience        = 30    # tăng patience cho medium model
min_delta       = 0.001   # cải thiện tối thiểu để tính là "tốt hơn"
best_val_loss   = float('inf')
epochs_no_improve = 0

# Loss history for plotting
train_sup_history  = []
train_phys_history = []
val_loss_history   = []

num_epochs = 150
for epoch in range(num_epochs):
    model_ema, avg_sup, avg_phys = train(model, model_ema, trainloader, optimizer, None, epoch, num_epochs, device, config)
    scheduler.step()
    val_loss = validate(model, valloader, device)
    overall_pct = (epoch + 1) / num_epochs * 100
    print(f"Epoch {epoch+1}/{num_epochs} ({overall_pct:.1f}%) "
          f"| train_sup={avg_sup:.4f} train_phys={avg_phys:.4f} "
          f"| val={val_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")

    train_sup_history.append(avg_sup)
    train_phys_history.append(avg_phys)
    val_loss_history.append(val_loss)

    if val_loss < best_val_loss - min_delta:
        best_val_loss = val_loss
        epochs_no_improve = 0
        # Lưu best checkpoint riêng
        best_ckpt_path = os.path.join(checkpoint_dir, 'best.pth')
        torch.save({
            'epoch': epoch + 1,
            'val_loss': val_loss,
            'model_state_dict': model.state_dict(),
            'model_ema_state_dict': model_ema.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, best_ckpt_path)
        print(f"  ✓ New best val_loss={val_loss:.4f} → saved to {best_ckpt_path}")
    else:
        epochs_no_improve += 1
        print(f"  No improvement ({epochs_no_improve}/{patience})")
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Lưu checkpoint định kỳ mỗi 10 epochs
    if (epoch + 1) % 10 == 0:
        ckpt_path = os.path.join(checkpoint_dir, f'epoch_{epoch+1:04d}.pth')
        torch.save({
            'epoch': epoch + 1,
            'val_loss': val_loss,
            'model_state_dict': model.state_dict(),
            'model_ema_state_dict': model_ema.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }, ckpt_path)
        print(f"  Saved periodic checkpoint: {ckpt_path}")

# Plot and save loss curves
plot_losses(
    train_sup_history,
    train_phys_history,
    val_loss_history,
    save_path=os.path.join(checkpoint_dir, 'loss_curve.png'),
)
