"""
Evaluation script for SpinTCN (smooth=True) on the full validation set.
Loads from spintcn_checkpoints/{size}_smooth/best.pth
"""

import torch
import numpy as np
import os
import matplotlib.pyplot as plt

from uplifting.transformations import get_transforms
from uplifting.data import TableTennisDataset
from uplifting.config import TrainConfig
from uplifting.helper import transform_rotationaxes
from uplifting.spintcn_model import get_spintcn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_SIZE  = 'base'
SMOOTH      = True
CHECKPOINT  = os.path.join('spintcn_checkpoints', f'{MODEL_SIZE}_smooth', 'best.pth')
ROT_SCALE   = 300.0
BATCH_SIZE  = 64
VISUALIZE_IDX = 0

# ── Load model ────────────────────────────────────────────────────────────────
model = get_spintcn(MODEL_SIZE, smooth=SMOOTH).to(device)
ckpt  = torch.load(CHECKPOINT, map_location=device, weights_only=True)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Loaded: {CHECKPOINT}  (epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")

# ── Dataset ───────────────────────────────────────────────────────────────────
config = TrainConfig(lr=1e-4, name='spintcn', size=MODEL_SIZE, debug=True, folder='test')
config.blur_strength = 0.4

valset    = TableTennisDataset('val', transforms=get_transforms(config, 'val'))
valloader = torch.utils.data.DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Valset size: {len(valset)}\n")

# ── Full-valset inference ─────────────────────────────────────────────────────
rows = []
sample_idx = 0

with torch.no_grad():
    for data in valloader:
        r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = data

        pred = model(r_world.to(device), mask.to(device), times.to(device))
        pred = pred.cpu() * ROT_SCALE                               # (B, 3) rad/s local

        gt_local = transform_rotationaxes(rotation, r_world)        # (B, 3) rad/s local

        for b in range(r_world.shape[0]):
            gt  = gt_local[b].numpy()
            pr  = pred[b].numpy()
            l2  = float(np.sqrt(np.sum((gt - pr) ** 2)))
            cos = float(np.dot(gt, pr) / (np.linalg.norm(gt) * np.linalg.norm(pr) + 1e-8))
            ang = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
            name = os.path.basename(valset.data_paths[sample_idx])
            rows.append((name, gt, pr, l2, ang))
            sample_idx += 1

# ── Print results table ───────────────────────────────────────────────────────
col_w = [22, 36, 36, 10, 12]
header = (
    f"{'Trajectory':<{col_w[0]}}"
    f"{'Ground Truth (x, y, z)':<{col_w[1]}}"
    f"{'Predicted   (x, y, z)':<{col_w[2]}}"
    f"{'L2':>{col_w[3]}}"
    f"{'Angle (°)':>{col_w[4]}}"
)
sep = '-' * sum(col_w)
print(header)
print(sep)
for name, gt, pr, l2, ang in rows:
    gt_str = f"[{gt[0]:7.2f}, {gt[1]:7.2f}, {gt[2]:7.2f}]"
    pr_str = f"[{pr[0]:7.2f}, {pr[1]:7.2f}, {pr[2]:7.2f}]"
    print(
        f"{name:<{col_w[0]}}"
        f"{gt_str:<{col_w[1]}}"
        f"{pr_str:<{col_w[2]}}"
        f"{l2:>{col_w[3]}.2f}"
        f"{ang:>{col_w[4]}.2f}"
    )
print(sep)

# ── Summary stats ─────────────────────────────────────────────────────────────
l2s     = np.array([r[3] for r in rows])
angs    = np.array([r[4] for r in rows])
gt_mags = np.array([np.linalg.norm(r[1]) for r in rows])
valid_ang = angs[gt_mags >= 20]

print(f"\nTotal trajectories : {len(rows)}")
print(f"Mean  L2    : {l2s.mean():.2f} ± {l2s.std():.2f}  |  Median: {np.median(l2s):.2f}")
print(f"Mean  Angle : {angs.mean():.2f}° ± {angs.std():.2f}°  |  Median: {np.median(angs):.2f}°")
print(f"Mean  Angle (|GT| ≥ 20 rad/s, n={len(valid_ang)}): "
      f"{valid_ang.mean():.2f}° ± {valid_ang.std():.2f}°  |  Median: {np.median(valid_ang):.2f}°")

# ── Save CSV ──────────────────────────────────────────────────────────────────
csv_path = f'val_results_spintcn_{MODEL_SIZE}_smooth.csv'
with open(csv_path, 'w') as f:
    f.write('trajectory,gt_x,gt_y,gt_z,pred_x,pred_y,pred_z,l2,angle_deg\n')
    for name, gt, pr, l2, ang in rows:
        f.write(f"{name},{gt[0]:.4f},{gt[1]:.4f},{gt[2]:.4f},"
                f"{pr[0]:.4f},{pr[1]:.4f},{pr[2]:.4f},{l2:.4f},{ang:.4f}\n")
print(f"\nResults saved → {csv_path}")

# ── Single trajectory visualisation ──────────────────────────────────────────
if VISUALIZE_IDX is not None:
    sample = valset[VISUALIZE_IDX]
    r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = sample

    with torch.no_grad():
        pred_vis = model(
            r_world.unsqueeze(0).to(device),
            mask.unsqueeze(0).to(device),
            times.unsqueeze(0).to(device),
        ).squeeze(0).cpu() * ROT_SCALE

    gt_vis = transform_rotationaxes(rotation.unsqueeze(0), r_world.unsqueeze(0)).squeeze(0)

    labels = ['ωx', 'ωy', 'ωz']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for i, ax in enumerate(axes):
        ax.bar(['GT', 'Pred'], [gt_vis[i].item(), pred_vis[i].item()])
        ax.set_title(labels[i]); ax.set_ylabel('rad/s')
    fig.suptitle(f'SpinTCN-{MODEL_SIZE} smooth={SMOOTH} | Angle={rows[VISUALIZE_IDX][4]:.1f}°')
    fig.tight_layout()
    out_png = f'vis_spintcn_{MODEL_SIZE}_smooth_{VISUALIZE_IDX}.png'
    fig.savefig(out_png)
    print(f"Visualisation saved → {out_png}")
    plt.close(fig)
