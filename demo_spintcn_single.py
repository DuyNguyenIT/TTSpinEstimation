"""
Demo: visualise a single trajectory with SpinTCN (vmid + attn pool).
Same plot layout as newtest.py:
  - left  : 3D trajectory (ball positions)
  - right : bar chart  GT vs Predicted per component (ωx, ωy, ωz)

Usage:
    python demo_spintcn_single.py          # uses VISUALIZE_IDX below
    python demo_spintcn_single.py 42       # pass index as CLI argument
"""

import sys
import torch
import numpy as np
import os
import matplotlib.pyplot as plt

from uplifting.transformations import get_transforms
from uplifting.data import TableTennisDataset
from uplifting.config import TrainConfig
from uplifting.helper import transform_rotationaxes
from uplifting.spintcn_model import get_spintcn

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_SIZE    = 'base'
SMOOTH        = True
USE_ATTN_POOL = True
CHECKPOINT    = os.path.join('spintcn_checkpoints', f'{MODEL_SIZE}_vmid_attn', 'best.pth')
ROT_SCALE     = 300.0

VISUALIZE_IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Load model ────────────────────────────────────────────────────────────────
model = get_spintcn(MODEL_SIZE, smooth=SMOOTH, use_attn_pool=USE_ATTN_POOL).to(device)
ckpt  = torch.load(CHECKPOINT, map_location=device, weights_only=True)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Loaded : {CHECKPOINT}  (epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")

# ── Dataset ───────────────────────────────────────────────────────────────────
config = TrainConfig(lr=1e-4, name='spintcn', size=MODEL_SIZE, debug=True, folder='test')
config.blur_strength = 0.4

valset = TableTennisDataset('val', transforms=get_transforms(config, 'val'))
n = len(valset)
print(f"Valset size: {n}")

if VISUALIZE_IDX >= n:
    print(f"Index {VISUALIZE_IDX} out of range (max {n-1}). Using 0.")
    VISUALIZE_IDX = 0

# ── Single-trajectory inference ───────────────────────────────────────────────
sample = valset[VISUALIZE_IDX]
r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = sample

with torch.no_grad():
    pred_vis = model(
        r_world.unsqueeze(0).to(device),
        mask.unsqueeze(0).to(device),
        times.unsqueeze(0).to(device),
    ).squeeze(0).cpu() * ROT_SCALE

gt_vis   = transform_rotationaxes(rotation.unsqueeze(0), r_world.unsqueeze(0)).squeeze(0).numpy()
pred_vis = pred_vis.numpy()

l2  = float(np.sqrt(np.sum((gt_vis - pred_vis) ** 2)))
cos = float(np.dot(gt_vis, pred_vis) / (np.linalg.norm(gt_vis) * np.linalg.norm(pred_vis) + 1e-8))
ang = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

traj_name = os.path.basename(valset.data_paths[VISUALIZE_IDX])

# ── Spin classifier ───────────────────────────────────────────────────────────
def classify_spin(omega, knuckleball_thresh=20.0):
    """Return a human-readable spin label from a 3D angular-velocity vector."""
    mag = float(np.linalg.norm(omega))
    if mag < knuckleball_thresh:
        return "knuckleball", mag
    ox, oy, oz = float(omega[0]), float(omega[1]), float(omega[2])
    dom = int(np.argmax(np.abs(omega)))   # dominant axis
    if dom == 0:
        label = "topspin"  if ox > 0 else "backspin"
    elif dom == 2:
        label = "sidespin-L" if oz > 0 else "sidespin-R"
    else:
        label = "mixed (ωy dominant)"
    return label, mag

# ── Print ─────────────────────────────────────────────────────────────────────
gt_label,   gt_mag   = classify_spin(gt_vis)
pred_label, pred_mag = classify_spin(pred_vis)

RPS = 1.0 / (2 * np.pi)   # factor: rad/s → rps

gt_rps   = gt_vis   * RPS
pred_rps = pred_vis * RPS
l2_rps   = l2 * RPS
err_rps  = (pred_vis - gt_vis) * RPS   # signed per-axis error

print(f"\nTrajectory #{VISUALIZE_IDX} : {traj_name}")
print(f"  GT   ω  = [{gt_vis[0]:8.2f}, {gt_vis[1]:8.2f}, {gt_vis[2]:8.2f}] rad/s"
      f"  = [{gt_rps[0]:6.2f}, {gt_rps[1]:6.2f}, {gt_rps[2]:6.2f}] rps"
      f"  |ω|={gt_mag:.2f} rad/s ({gt_mag*RPS:.2f} rps)  →  {gt_label}")
print(f"  Pred ω  = [{pred_vis[0]:8.2f}, {pred_vis[1]:8.2f}, {pred_vis[2]:8.2f}] rad/s"
      f"  = [{pred_rps[0]:6.2f}, {pred_rps[1]:6.2f}, {pred_rps[2]:6.2f}] rps"
      f"  |ω|={pred_mag:.2f} rad/s ({pred_mag*RPS:.2f} rps)  →  {pred_label}")
mag_err_rps = (pred_mag - gt_mag) * RPS   # signed magnitude error in rps

print(f"  Error Δω = [{err_rps[0]:+6.2f}, {err_rps[1]:+6.2f}, {err_rps[2]:+6.2f}] rps  (per axis, signed)")
print(f"  L2 = {l2:.2f} rad/s ({l2_rps:.2f} rps)   "
      f"Total RPS: GT={gt_mag*RPS:.2f}  Pred={pred_mag*RPS:.2f}  Δ={mag_err_rps:+.2f} rps   "
      f"Angle = {ang:.2f}°  |  "
      f"{'✓ CORRECT spin type' if gt_label == pred_label else f'✗ WRONG  ({gt_label} vs {pred_label})'}")

valid_frames = mask.bool().numpy()
valid_pos    = r_world.numpy()[valid_frames]
print(f"  Valid frames : {valid_frames.sum()} / {len(valid_frames)}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 5))
fig.suptitle(
    f"SpinTCN-{MODEL_SIZE} vmid+attn  |  Trajectory #{VISUALIZE_IDX}  ({traj_name})\n"
    f"GT: {gt_label} ({gt_mag:.1f} rad/s)   Pred: {pred_label} ({pred_mag:.1f} rad/s)",
    fontsize=11
)

# Left: 3D trajectory
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot(valid_pos[:, 0], valid_pos[:, 1], valid_pos[:, 2],
         'b-o', markersize=3, linewidth=1)
ax1.scatter(valid_pos[0, 0],  valid_pos[0, 1],  valid_pos[0, 2],
            c='green',  s=60, zorder=5, label='start')
ax1.scatter(valid_pos[-1, 0], valid_pos[-1, 1], valid_pos[-1, 2],
            c='red',    s=60, zorder=5, label='end')
ax1.set_title(f"3D Trajectory  ({valid_frames.sum()} frames)")
ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)"); ax1.set_zlabel("Z (m)")
ax1.legend(fontsize=8)

# Right: GT vs Predicted bar chart
ax2 = fig.add_subplot(122)
xlabels = ['ωx', 'ωy', 'ωz']
x     = np.arange(3)
width = 0.35
ax2.bar(x - width/2, gt_vis,   width, label='Ground Truth', color='steelblue')
ax2.bar(x + width/2, pred_vis, width, label='Predicted',    color='tomato')
ax2.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax2.set_xticks(x)
ax2.set_xticklabels(xlabels, fontsize=12)
ax2.set_ylabel('rad/s')
correct_str = "✓ CORRECT" if gt_label == pred_label else "✗ WRONG"
ax2.set_title(f"Rotation vector  |  L2={l2:.2f} rad/s   Angle={ang:.1f}°\n"
              f"GT: {gt_label}  →  Pred: {pred_label}   {correct_str}", fontsize=10)
ax2.legend()

plt.tight_layout()
save_path = f"demo_spintcn_{VISUALIZE_IDX}.png"
plt.savefig(save_path, dpi=100)
plt.show()
print(f"\nFigure saved → {save_path}")
