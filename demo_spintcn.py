"""
Quick demo: chạy SpinTCN (vmid + attn) với 1 trajectory duy nhất.
Usage:
    python demo_spintcn.py              # trajectory đầu tiên trong val set
    python demo_spintcn.py --idx 42     # trajectory thứ 42
    python demo_spintcn.py --idx 42 --split test
"""

import argparse
import os
import numpy as np
import torch

from uplifting.transformations import get_transforms
from uplifting.data import TableTennisDataset
from uplifting.config import TrainConfig
from uplifting.helper import transform_rotationaxes
from uplifting.spintcn_model import get_spintcn

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--idx',        type=int,   default=0,              help='Index trong dataset split')
parser.add_argument('--split',      type=str,   default='val',          help='val | test | train')
parser.add_argument('--checkpoint', type=str,   default='spintcn_checkpoints/base_vmid_attn/best.pth')
parser.add_argument('--size',       type=str,   default='base')
args = parser.parse_args()

ROT_SCALE = 300.0
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Load model ────────────────────────────────────────────────────────────────
model = get_spintcn(args.size, smooth=True, use_attn_pool=True).to(device)
ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=True)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Checkpoint  : {args.checkpoint}")
print(f"Saved epoch : {ckpt['epoch']}  |  val_loss = {ckpt['val_loss']:.4f}")

# ── Load single trajectory ────────────────────────────────────────────────────
config = TrainConfig(lr=1e-4, name='spintcn', size=args.size, debug=True, folder='test')
config.blur_strength = 0.4

dataset = TableTennisDataset(args.split, transforms=get_transforms(config, args.split))
total   = len(dataset)
print(f"\nDataset split = '{args.split}'  |  total = {total} trajectories")

idx = args.idx % total   # wrap around nếu idx quá lớn
print(f"Running inference on trajectory index {idx}: {dataset.data_paths[idx]}\n")

# lấy 1 sample, thêm batch dimension
sample = dataset[idx]
r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = sample

r_world_b = r_world.unsqueeze(0).to(device)   # (1, T, 3)
mask_b    = mask.unsqueeze(0).to(device)       # (1, T)
times_b   = times.unsqueeze(0).to(device)      # (1, T)

with torch.no_grad():
    pred_norm = model(r_world_b, mask_b, times_b)   # (1, 3)  normalised
pred_local = pred_norm.cpu().squeeze(0) * ROT_SCALE  # (3)  rad/s

# Ground-truth: transform to local frame (same as training)
gt_local = transform_rotationaxes(
    rotation.unsqueeze(0),
    r_world.unsqueeze(0)
).squeeze(0)  # (3)

gt  = gt_local.numpy()
pr  = pred_local.numpy()

gt_mag = float(np.linalg.norm(gt))
pr_mag = float(np.linalg.norm(pr))
l2     = float(np.sqrt(np.sum((gt - pr) ** 2)))
cos    = float(np.dot(gt, pr) / (gt_mag * pr_mag + 1e-8))
angle  = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

# ── Print results ─────────────────────────────────────────────────────────────
print("=" * 55)
print(f"  Ground Truth  : [{gt[0]:8.2f}, {gt[1]:8.2f}, {gt[2]:8.2f}]  rad/s")
print(f"  Predicted     : [{pr[0]:8.2f}, {pr[1]:8.2f}, {pr[2]:8.2f}]  rad/s")
print(f"  GT magnitude  : {gt_mag:8.2f} rad/s")
print(f"  Pred magnitude: {pr_mag:8.2f} rad/s")
print("-" * 55)
print(f"  L2 error      : {l2:8.2f} rad/s")
print(f"  Angle error   : {angle:8.2f}°")
print("=" * 55)

# Số frames hợp lệ (mask=True)
n_valid = int(mask.sum().item())
print(f"\n  Valid frames  : {n_valid}/{mask.shape[0]}")
print(f"  Times range   : {times[0].item():.4f}s → {times[n_valid-1].item():.4f}s")

# In các vị trí đầu vào (10 frame đầu)
print(f"\n  Ball positions (first 10 valid frames, in metres):")
print(f"  {'t (s)':<10} {'x':>8} {'y':>8} {'z':>8}")
r_np = r_world.numpy()
t_np = times.numpy()
for i in range(min(10, n_valid)):
    print(f"  {t_np[i]:<10.4f} {r_np[i,0]:>8.4f} {r_np[i,1]:>8.4f} {r_np[i,2]:>8.4f}")
if n_valid > 10:
    print(f"  ... ({n_valid - 10} more frames)")
