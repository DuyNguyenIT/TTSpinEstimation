"""
Training script cho SpinTCN: 6-channel (a_res + v_mid) + SG smoothing + Attention pooling.
Checkpoints saved to: spintcn_checkpoints/{size}_vmid_attn/
"""

import torch
import torch.nn.functional as F
import os
import numpy as np
import matplotlib.pyplot as plt
import random

from uplifting.transformations import get_transforms
from uplifting.helper import update_ema, transform_rotationaxes
from uplifting.data import TableTennisDataset
from uplifting.config import TrainConfig
from uplifting.spintcn_model import get_spintcn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

_ROT_SCALE = 300.0


LAMBDA_MAG = 0.1   # weight for magnitude loss vs angle loss

def _chordal_loss(pred, target):
    return torch.mean(torch.sqrt(torch.sum((pred - target) ** 2, dim=1) + 1e-8))

def _split_loss(pred, target):
    """Angle loss + magnitude loss.
    - angle_loss  : 1 - cosine_similarity  (range 0-2, optimises direction)
    - mag_loss    : MSE on scalar speed    (optimises |ω|)
    """
    angle_loss = (1.0 - F.cosine_similarity(pred, target, dim=1)).mean()
    mag_loss   = F.mse_loss(pred.norm(dim=1), target.norm(dim=1))
    return angle_loss + LAMBDA_MAG * mag_loss


def train_epoch(model, model_ema, loader, optimizer, epoch, num_epochs, device, ema_decay):
    model.train()
    total_loss, n = 0.0, 0
    for i, data in enumerate(loader):
        r_img, table_img, mask, r_world, rotation, times, hits, _, _ = data
        mask     = mask.to(device)
        rotation = rotation.to(device)
        r_world  = r_world.to(device)
        times    = times.to(device)

        rotation_n = transform_rotationaxes(rotation, r_world) / _ROT_SCALE

        optimizer.zero_grad()
        pred = model(r_world, mask, times)
        loss = _split_loss(pred, rotation_n)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model_ema = update_ema(model, model_ema, alpha=ema_decay)

        total_loss += loss.item()
        n += 1
        pct = (i + 1) / len(loader) * 100
        print(f"\r  [{epoch+1}/{num_epochs}] {pct:5.1f}% | loss={total_loss/n:.4f}",
              end='', flush=True)
    print()
    return model_ema, total_loss / max(n, 1)


def validate_epoch(model, loader, device):
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for data in loader:
            r_img, table_img, mask, r_world, rotation, times, hits, _, _ = data
            mask     = mask.to(device)
            rotation = rotation.to(device)
            r_world  = r_world.to(device)
            times    = times.to(device)
            rotation_n = transform_rotationaxes(rotation, r_world) / _ROT_SCALE
            pred = model(r_world, mask, times)
            total_loss += _split_loss(pred, rotation_n).item()
            n += 1
    return total_loss / max(n, 1)


def plot_losses(train_losses, val_losses, save_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(train_losses) + 1), train_losses, label='train')
    ax.plot(range(1, len(val_losses)   + 1), val_losses,   label='val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('SpinTCN vmid + Attention Pooling'); ax.legend()
    fig.tight_layout(); fig.savefig(save_path); plt.close(fig)
    print(f"Loss curve saved → {save_path}")


# ── Config ────────────────────────────────────────────────────────────────────
torch.manual_seed(42); random.seed(42); np.random.seed(42)

MODEL_SIZE      = 'base'
LR              = 3e-4
BATCH_SIZE      = 32
NUM_EPOCHS      = 200
PATIENCE        = 30
MIN_DELTA       = 0.001
WARMUP_EPOCHS   = 10
EMA_DECAY       = 0.999
SMOOTH          = True
USE_ATTN_POOL   = True    # ← attention pooling bật
USE_RESIDUAL    = True    # ← residual prediction bật

config = TrainConfig(lr=LR, name='spintcn', size=MODEL_SIZE, debug=True, folder='test')
config.blur_strength = 0.4

# ── Model ─────────────────────────────────────────────────────────────────────
model     = get_spintcn(MODEL_SIZE, smooth=SMOOTH, use_attn_pool=USE_ATTN_POOL, use_residual=USE_RESIDUAL).to(device)
model_ema = get_spintcn(MODEL_SIZE, smooth=SMOOTH, use_attn_pool=USE_ATTN_POOL, use_residual=USE_RESIDUAL).to(device)
model_ema.load_state_dict(model.state_dict())

n_params = sum(p.numel() for p in model.parameters())
print(f"SpinTCN-{MODEL_SIZE} (smooth={SMOOTH}, attn_pool={USE_ATTN_POOL}): {n_params:,} parameters")

checkpoint_dir = os.path.join('spintcn_checkpoints', f'{MODEL_SIZE}_vmid_attn_240fps_splitloss_residual')
os.makedirs(checkpoint_dir, exist_ok=True)

_resume = os.path.join(checkpoint_dir, 'best.pth')
start_epoch = 0
if os.path.exists(_resume):
    ckpt = torch.load(_resume, map_location=device, weights_only=True)
    try:
        model.load_state_dict(ckpt['model_state_dict'])
        model_ema.load_state_dict(ckpt['model_ema_state_dict'])
        start_epoch = ckpt['epoch']
        print(f"Resumed from {_resume} (epoch {start_epoch})")
    except Exception as e:
        print(f"Cannot resume ({e}) — starting fresh")

# ── Data ──────────────────────────────────────────────────────────────────────
trainset = TableTennisDataset('train', transforms=get_transforms(config, 'train'))
valset   = TableTennisDataset('val',   transforms=get_transforms(config, 'val'))
print(f"Trainset: {len(trainset)}  |  Valset: {len(valset)}")

trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
valloader   = torch.utils.data.DataLoader(valset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ── Optimiser + Scheduler ─────────────────────────────────────────────────────
optimizer    = torch.optim.Adam(model.parameters(), lr=LR)
sched_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-2, end_factor=1.0, total_iters=WARMUP_EPOCHS)
sched_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)
scheduler    = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[sched_warmup, sched_cosine], milestones=[WARMUP_EPOCHS])

print(f"Checkpoints → {checkpoint_dir}")

# ── Training loop ─────────────────────────────────────────────────────────────
best_val, no_improve = float('inf'), 0
train_history, val_history = [], []

for epoch in range(start_epoch, NUM_EPOCHS):
    model_ema, avg_train = train_epoch(model, model_ema, trainloader, optimizer, epoch, NUM_EPOCHS, device, EMA_DECAY)
    scheduler.step()
    avg_val = validate_epoch(model, valloader, device)

    pct = (epoch + 1) / NUM_EPOCHS * 100
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} ({pct:.1f}%) | train={avg_train:.4f} | val={avg_val:.4f} | lr={scheduler.get_last_lr()[0]:.2e}")
    train_history.append(avg_train)
    val_history.append(avg_val)

    if avg_val < best_val - MIN_DELTA:
        best_val, no_improve = avg_val, 0
        best_path = os.path.join(checkpoint_dir, 'best.pth')
        torch.save({'epoch': epoch + 1, 'val_loss': avg_val,
                    'model_state_dict': model.state_dict(),
                    'model_ema_state_dict': model_ema.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()}, best_path)
        print(f"  ✓ New best val={avg_val:.4f} → {best_path}")
    else:
        no_improve += 1
        print(f"  No improvement ({no_improve}/{PATIENCE})")
        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if (epoch + 1) % 10 == 0:
        p = os.path.join(checkpoint_dir, f'epoch_{epoch+1:04d}.pth')
        torch.save({'epoch': epoch + 1, 'val_loss': avg_val,
                    'model_state_dict': model.state_dict(),
                    'model_ema_state_dict': model_ema.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()}, p)
        print(f"  Saved periodic checkpoint: {p}")

plot_losses(train_history, val_history, os.path.join(checkpoint_dir, 'loss_curve.png'))
