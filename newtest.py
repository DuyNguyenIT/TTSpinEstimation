import torch
import numpy as np
import os

from uplifting.transformations import get_transforms
from uplifting.data import TableTennisDataset
from uplifting.model import get_model
from uplifting.config import TrainConfig
from uplifting.helper import transform_rotationaxes

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Config ─────────────────────────────────────────────────────────────────────
model_name  = "singlestage3d"
model_size  = "base"
checkpoint  = "physic_checkpoints/singlestage3d_base/best.pth" #check point model base
ROT_SCALE   = 300.0

# ── Load model ─────────────────────────────────────────────────────────────────
config = TrainConfig(lr=1e-4, name=model_name, size=model_size, debug=True, folder="test")
config.blur_strength = 0.4

model = get_model(model_name, model_size).to(device)
ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Loaded checkpoint: {checkpoint}  (epoch {ckpt['epoch']})")

# ── Load valset ────────────────────────────────────────────────────────────────
valset    = TableTennisDataset("val", transforms=get_transforms(config, "val"))
valloader = torch.utils.data.DataLoader(valset, batch_size=64, shuffle=False, num_workers=0)
print(f"Valset size: {len(valset)}\n")

# ── Inference over all trajectories ───────────────────────────────────────────
rows = []   # (name, gt_local, pred_local, l2, angle_deg)
sample_idx = 0

with torch.no_grad():
    for data in valloader:
        r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = data
        r_world_d = r_world.to(device)
        mask_d    = mask.to(device)
        times_d   = times.to(device)

        pred = model(r_world_d, mask_d, times_d)          # (B, 3) normalised local
        pred = pred.cpu() * ROT_SCALE                      # unnormalise

        gt_local = transform_rotationaxes(rotation, r_world)  # (B, 3) local frame

        for b in range(r_world.shape[0]):
            gt  = gt_local[b].numpy()
            pr  = pred[b].numpy()
            l2  = float(np.sqrt(np.sum((gt - pr) ** 2)))
            cos = float(np.dot(gt, pr) / (np.linalg.norm(gt) * np.linalg.norm(pr) + 1e-8))
            ang = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            name = os.path.basename(valset.data_paths[sample_idx])
            rows.append((name, gt, pr, l2, ang))
            sample_idx += 1

# ── Print table ───────────────────────────────────────────────────────────────
col_w = [22, 36, 36, 10, 12]
header = (
    f"{'Trajectory':<{col_w[0]}}"
    f"{'Ground Truth (x, y, z)':<{col_w[1]}}"
    f"{'Predicted   (x, y, z)':<{col_w[2]}}"
    f"{'L2':>{col_w[3]}}"
    f"{'Angle (°)':>{col_w[4]}}"
)
sep = "-" * sum(col_w)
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
l2s   = np.array([r[3] for r in rows])
angs  = np.array([r[4] for r in rows])
gt_mags = np.array([np.linalg.norm(r[1]) for r in rows])

# Exclude near-zero spin (magnitude < 20 rad/s) for angle stats
valid_ang = angs[gt_mags >= 20]

print(f"\nTotal trajectories : {len(rows)}")
print(f"Mean  L2 error     : {l2s.mean():.2f} ± {l2s.std():.2f}  |  Median: {np.median(l2s):.2f} ± {np.std(l2s):.2f}")
print(f"Mean  Angle error  : {angs.mean():.2f}° ± {angs.std():.2f}°  |  Median: {np.median(angs):.2f}° ± {np.std(angs):.2f}°")
print(f"Mean  Angle error  (|GT| ≥ 20 rad/s, n={len(valid_ang)}): {valid_ang.mean():.2f}° ± {valid_ang.std():.2f}°  |  Median: {np.median(valid_ang):.2f}° ± {np.std(valid_ang):.2f}°")

# ── Save to CSV ───────────────────────────────────────────────────────────────
csv_path = "val_results.csv"
with open(csv_path, "w") as f:
    f.write("trajectory,gt_x,gt_y,gt_z,pred_x,pred_y,pred_z,l2,angle_deg\n")
    for name, gt, pr, l2, ang in rows:
        f.write(f"{name},{gt[0]:.4f},{gt[1]:.4f},{gt[2]:.4f},"
                f"{pr[0]:.4f},{pr[1]:.4f},{pr[2]:.4f},{l2:.4f},{ang:.4f}\n")
print(f"\nResults saved to {csv_path}")


# ── Visualize một trajectory cụ thể ───────────────────────────────────────────
import matplotlib.pyplot as plt

VISUALIZE_IDX = 1258   # ← đổi index ở đây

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

l2_vis  = float(np.sqrt(np.sum((gt_vis - pred_vis) ** 2)))
cos_vis = float(np.dot(gt_vis, pred_vis) / (np.linalg.norm(gt_vis) * np.linalg.norm(pred_vis) + 1e-8))
ang_vis = float(np.degrees(np.arccos(np.clip(cos_vis, -1, 1))))

valid_frames = mask.bool()
valid_pos    = r_world.numpy()[valid_frames]

fig = plt.figure(figsize=(12, 5))
fig.suptitle(f"Trajectory #{VISUALIZE_IDX}  ({os.path.basename(valset.data_paths[VISUALIZE_IDX])})", fontsize=12)

ax1 = fig.add_subplot(121, projection='3d')
ax1.plot(valid_pos[:, 0], valid_pos[:, 1], valid_pos[:, 2], 'b-o', markersize=3)
ax1.set_title("3D Trajectory (input)")
ax1.set_xlabel("X"); ax1.set_ylabel("Y"); ax1.set_zlabel("Z")

ax2 = fig.add_subplot(122)
xlabels = ['x', 'y', 'z']
x = np.arange(3)
width = 0.35
ax2.bar(x - width/2, gt_vis,   width, label='Ground Truth', color='steelblue')
ax2.bar(x + width/2, pred_vis, width, label='Predicted',    color='tomato')
ax2.set_xticks(x); ax2.set_xticklabels(xlabels)
ax2.set_title(f"Rotation vector  |  L2={l2_vis:.2f}  angle={ang_vis:.1f}°")
ax2.legend()

plt.tight_layout()
save_path = f"result_traj{VISUALIZE_IDX}.png"
plt.savefig(save_path, dpi=100)
plt.show()
print(f"Saved figure: {save_path}")

