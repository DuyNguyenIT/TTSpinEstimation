"""
Unified benchmark for all spin estimation models.

Usage:
    python eval_benchmark.py

Outputs:
    - Console: comparison table with all metrics
    - benchmark_results.csv: per-model aggregate metrics
    - benchmark_per_sample.csv: per-trajectory results for all models
"""

import time
import torch
import numpy as np
import os
import csv
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from uplifting.transformations import get_transforms
from uplifting.data import TableTennisDataset
from uplifting.config import TrainConfig
from uplifting.helper import transform_rotationaxes
from uplifting.spintcn_model import get_spintcn
from uplifting.spintransformer_model import get_spintransformer

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

ROT_SCALE  = 300.0
BATCH_SIZE = 64

# ── Model registry ────────────────────────────────────────────────────────────
# Add / remove entries here to include / exclude models from the benchmark.
#
# Each entry:
#   name       : display name in the table
#   checkpoint : path to best.pth
#   factory    : callable → nn.Module (before .to(device))
# ─────────────────────────────────────────────────────────────────────────────
MODEL_REGISTRY = [
    {
        'name'      : 'SpinTCN-base (attn)',
        'checkpoint': os.path.join('spintcn_checkpoints', 'base_vmid_attn', 'best.pth'),
        'factory'   : lambda: get_spintcn('base', smooth=True, use_attn_pool=True, use_residual=False),
    },
    {
        'name'      : 'SpinTCN-base (attn+res)',
        'checkpoint': os.path.join('spintcn_checkpoints', 'base_vmid_attn_240fps_splitloss_residual', 'best.pth'),
        'factory'   : lambda: get_spintcn('base', smooth=True, use_attn_pool=True, use_residual=True),
    },
    {
        'name'      : 'SpinTransformer-base',
        'checkpoint': os.path.join('spintcn_checkpoints', 'base_transformer', 'best.pth'),
        'factory'   : lambda: get_spintransformer('base', smooth=True, use_residual=True),
    },
]

# ── Dataset (shared across all models) ───────────────────────────────────────
config = TrainConfig(lr=1e-4, name='benchmark', size='base', debug=True, folder='test')
config.blur_strength = 0.4

valset    = TableTennisDataset('val', transforms=get_transforms(config, 'val'))
valloader = torch.utils.data.DataLoader(
    valset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Valset size: {len(valset)}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def angular_error_deg(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """Angle between GT and predicted vectors, in degrees. Shape: (N,)"""
    dot   = np.sum(gt * pr, axis=1)
    n_gt  = np.linalg.norm(gt, axis=1) + 1e-8
    n_pr  = np.linalg.norm(pr, axis=1) + 1e-8
    cos   = np.clip(dot / (n_gt * n_pr), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def l2_error(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    return np.linalg.norm(gt - pr, axis=1)


def per_axis_mae(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """MAE per axis. Returns (3,)"""
    return np.mean(np.abs(gt - pr), axis=0)


def sign_accuracy(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """Fraction of samples where sign matches per axis. Returns (3,) in [0,1]"""
    return np.mean(np.sign(gt) == np.sign(pr), axis=0)


def measure_inference_ms(model, valloader, n_warmup: int = 3) -> float:
    """Average inference time in ms per trajectory (GPU-synced)."""
    model.eval()
    timings = []
    idx = 0
    with torch.no_grad():
        for data in valloader:
            _, _, mask, r_world, _, times, _, _, _ = data
            r_world = r_world.to(device)
            mask    = mask.to(device)
            times   = times.to(device)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(r_world, mask, times)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            idx += 1
            if idx > n_warmup:
                timings.append((t1 - t0) * 1000 / r_world.shape[0])  # ms / sample
    return float(np.mean(timings)) if timings else float('nan')


# ─────────────────────────────────────────────────────────────────────────────
# Run benchmark
# ─────────────────────────────────────────────────────────────────────────────

all_results   = []   # list of dicts, one per model
per_sample_rows = [] # (model_name, traj_name, gt_x, gt_y, gt_z, pr_x, pr_y, pr_z, l2, ang)

SPIN_BINS = [
    ('low  (|ω|<20)',    0,   20),
    ('mid  (20-100)',   20,  100),
    ('high (|ω|>100)', 100, 9999),
]

for entry in MODEL_REGISTRY:
    name  = entry['name']
    ckpt_path = entry['checkpoint']

    if not os.path.exists(ckpt_path):
        print(f"[SKIP] {name} — checkpoint not found: {ckpt_path}")
        continue

    print(f"Evaluating: {name}")
    model = entry['factory']().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    epoch    = ckpt.get('epoch', '?')
    print(f"  Loaded epoch={epoch}  params={n_params:,}")

    # ── Inference ────────────────────────────────────────────────────────────
    all_gt, all_pr = [], []
    traj_names     = []
    sample_idx     = 0

    with torch.no_grad():
        for data in valloader:
            r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = data
            pred     = model(r_world.to(device), mask.to(device), times.to(device))
            pred     = pred.cpu() * ROT_SCALE
            gt_local = transform_rotationaxes(rotation, r_world)          # (B, 3)

            all_gt.append(gt_local.numpy())
            all_pr.append(pred.numpy())
            for b in range(r_world.shape[0]):
                traj_names.append(os.path.basename(valset.data_paths[sample_idx]))
                sample_idx += 1

    gt_arr = np.concatenate(all_gt, axis=0)   # (N, 3)
    pr_arr = np.concatenate(all_pr, axis=0)   # (N, 3)
    N      = gt_arr.shape[0]

    # ── Compute metrics ───────────────────────────────────────────────────────
    angs      = angular_error_deg(gt_arr, pr_arr)          # (N,)
    l2s       = l2_error(gt_arr, pr_arr)                   # (N,)
    ax_mae    = per_axis_mae(gt_arr, pr_arr)               # (3,)
    sign_acc  = sign_accuracy(gt_arr, pr_arr)              # (3,)
    gt_mags   = np.linalg.norm(gt_arr, axis=1)             # (N,)

    # Angular error for trajectories with meaningful spin
    valid_mask   = gt_mags >= 20
    angs_valid   = angs[valid_mask]

    # Binned angular error
    bin_stats = {}
    for bname, lo, hi in SPIN_BINS:
        bmask = (gt_mags >= lo) & (gt_mags < hi)
        bin_angs = angs[bmask]
        bin_stats[bname] = (bin_angs.mean() if len(bin_angs) else float('nan'),
                            len(bin_angs))

    # Inference speed
    inf_ms = measure_inference_ms(model, valloader)

    result = {
        'name'         : name,
        'n_params'     : n_params,
        'epoch'        : epoch,
        'n_samples'    : N,
        'mean_ang'     : angs.mean(),
        'median_ang'   : np.median(angs),
        'mean_ang_v20' : angs_valid.mean() if len(angs_valid) else float('nan'),
        'n_valid'      : int(valid_mask.sum()),
        'mean_l2'      : l2s.mean(),
        'median_l2'    : np.median(l2s),
        'mae_x'        : ax_mae[0],
        'mae_y'        : ax_mae[1],
        'mae_z'        : ax_mae[2],
        'sign_x'       : sign_acc[0] * 100,
        'sign_y'       : sign_acc[1] * 100,
        'sign_z'       : sign_acc[2] * 100,
        'bin_stats'    : bin_stats,
        'inf_ms'       : inf_ms,
    }
    all_results.append(result)

    # Per-sample rows
    for i in range(N):
        per_sample_rows.append((
            name, traj_names[i],
            gt_arr[i, 0], gt_arr[i, 1], gt_arr[i, 2],
            pr_arr[i, 0], pr_arr[i, 1], pr_arr[i, 2],
            l2s[i], angs[i],
        ))

    print(f"  Mean Angle={angs.mean():.2f}°  |  Mean L2={l2s.mean():.2f} rad/s  |  {inf_ms:.3f} ms/traj\n")

if not all_results:
    print("No models evaluated. Check checkpoints.")
    exit()


# ─────────────────────────────────────────────────────────────────────────────
# Print comparison tables
# ─────────────────────────────────────────────────────────────────────────────

W = [28, 9, 10, 12, 12, 9, 10, 11]   # column widths

def _hline(char='─'):
    print(char * sum(W))

def _row(*cells, sep='│'):
    cols = [str(c) for c in cells]
    out = ''
    for w, c in zip(W, cols):
        out += c.center(w)
    print(sep + out + sep)

print('\n' + '═' * sum(W))
print(' SPIN ESTIMATION — MODEL COMPARISON '.center(sum(W), '═'))
print('═' * sum(W))

# ── Table 1: Main metrics ─────────────────────────────────────────────────────
print('\n── Main Metrics ──')
print(f"{'Model':<{W[0]}} {'#Params':>{W[1]}} {'Epoch':>{W[2]}} {'Ang Mean°':>{W[3]}} {'Ang Med°':>{W[4]}} {'Ang≥20°':>{W[5]}} {'L2 Mean':>{W[6]}} {'ms/traj':>{W[7]}}")
print('─' * sum(W))
for r in all_results:
    print(
        f"{r['name']:<{W[0]}} "
        f"{r['n_params']:>{W[1]},} "
        f"{str(r['epoch']):>{W[2]}} "
        f"{r['mean_ang']:>{W[3]}.2f} "
        f"{r['median_ang']:>{W[4]}.2f} "
        f"{r['mean_ang_v20']:>{W[5]}.2f} "
        f"{r['mean_l2']:>{W[6]}.2f} "
        f"{r['inf_ms']:>{W[7]}.3f}"
    )
print('─' * sum(W))

# ── Table 2: Per-axis metrics ──────────────────────────────────────────────────
print('\n── Per-Axis MAE (rad/s)  |  Sign Accuracy (%) ──')
W2 = [28, 11, 11, 11, 11, 11, 11]
print(f"{'Model':<{W2[0]}} {'MAE_ωx':>{W2[1]}} {'MAE_ωy':>{W2[2]}} {'MAE_ωz':>{W2[3]}} {'Sign_ωx%':>{W2[4]}} {'Sign_ωy%':>{W2[5]}} {'Sign_ωz%':>{W2[6]}}")
print('─' * sum(W2))
for r in all_results:
    print(
        f"{r['name']:<{W2[0]}} "
        f"{r['mae_x']:>{W2[1]}.2f} "
        f"{r['mae_y']:>{W2[2]}.2f} "
        f"{r['mae_z']:>{W2[3]}.2f} "
        f"{r['sign_x']:>{W2[4]}.1f} "
        f"{r['sign_y']:>{W2[5]}.1f} "
        f"{r['sign_z']:>{W2[6]}.1f}"
    )
print('─' * sum(W2))

# ── Table 3: Binned angular error ─────────────────────────────────────────────
print('\n── Angular Error by Spin Speed (Mean °) ──')
bin_names = [b[0] for b in SPIN_BINS]
W3 = [28] + [18] * len(bin_names)
header3 = f"{'Model':<{W3[0]}}" + ''.join(f"{b:>{W3[i+1]}}" for i, b in enumerate(bin_names))
print(header3)
print('─' * sum(W3))
for r in all_results:
    row3 = f"{r['name']:<{W3[0]}}"
    for i, (bname, _, __) in enumerate(SPIN_BINS):
        mean_b, cnt = r['bin_stats'][bname]
        cell = f"{mean_b:.2f} (n={cnt})"
        row3 += f"{cell:>{W3[i+1]}}"
    print(row3)
print('─' * sum(W3))

print()


# ─────────────────────────────────────────────────────────────────────────────
# Save CSVs
# ─────────────────────────────────────────────────────────────────────────────

# Aggregate results
agg_path = 'benchmark_results.csv'
with open(agg_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'model', 'n_params', 'epoch', 'n_samples',
        'mean_ang_deg', 'median_ang_deg', 'mean_ang_v20_deg', 'n_valid',
        'mean_l2', 'median_l2',
        'mae_x', 'mae_y', 'mae_z',
        'sign_x_pct', 'sign_y_pct', 'sign_z_pct',
        'inf_ms_per_traj',
    ] + [f'ang_bin_{b[0].strip()}' for b in SPIN_BINS])
    for r in all_results:
        bin_vals = [r['bin_stats'][b[0]][0] for b in SPIN_BINS]
        writer.writerow([
            r['name'], r['n_params'], r['epoch'], r['n_samples'],
            r['mean_ang'], r['median_ang'], r['mean_ang_v20'], r['n_valid'],
            r['mean_l2'], r['median_l2'],
            r['mae_x'], r['mae_y'], r['mae_z'],
            r['sign_x'], r['sign_y'], r['sign_z'],
            r['inf_ms'],
        ] + bin_vals)
print(f"Aggregate results saved → {agg_path}")

# Per-sample results
per_path = 'benchmark_per_sample.csv'
with open(per_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['model', 'trajectory',
                     'gt_x', 'gt_y', 'gt_z',
                     'pred_x', 'pred_y', 'pred_z',
                     'l2', 'angle_deg'])
    for row in per_sample_rows:
        writer.writerow(row)
print(f"Per-sample results  saved → {per_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation: bar chart comparison
# ─────────────────────────────────────────────────────────────────────────────
if len(all_results) >= 2:
    model_names = [r['name'] for r in all_results]
    x = np.arange(len(model_names))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Mean angular error
    axes[0].bar(x, [r['mean_ang'] for r in all_results], width=0.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(model_names, rotation=15, ha='right')
    axes[0].set_ylabel('Mean Angular Error (°)')
    axes[0].set_title('Angular Error')
    for xi, r in zip(x, all_results):
        axes[0].text(xi, r['mean_ang'] + 0.2, f"{r['mean_ang']:.2f}", ha='center', fontsize=8)

    # Per-axis MAE
    mae_data = np.array([[r['mae_x'], r['mae_y'], r['mae_z']] for r in all_results])
    axes[1].bar(x - w/2, mae_data[:, 0], width=w/1.5, label='ωx')
    axes[1].bar(x,       mae_data[:, 1], width=w/1.5, label='ωy')
    axes[1].bar(x + w/2, mae_data[:, 2], width=w/1.5, label='ωz')
    axes[1].set_xticks(x); axes[1].set_xticklabels(model_names, rotation=15, ha='right')
    axes[1].set_ylabel('MAE (rad/s)')
    axes[1].set_title('Per-Axis MAE')
    axes[1].legend()

    # Sign accuracy
    sign_data = np.array([[r['sign_x'], r['sign_y'], r['sign_z']] for r in all_results])
    axes[2].bar(x - w/2, sign_data[:, 0], width=w/1.5, label='ωx')
    axes[2].bar(x,       sign_data[:, 1], width=w/1.5, label='ωy')
    axes[2].bar(x + w/2, sign_data[:, 2], width=w/1.5, label='ωz')
    axes[2].set_xticks(x); axes[2].set_xticklabels(model_names, rotation=15, ha='right')
    axes[2].set_ylabel('Sign Accuracy (%)')
    axes[2].set_title('Sign Accuracy per Axis')
    axes[2].set_ylim(0, 105)
    axes[2].legend()

    fig.tight_layout()
    out_png = 'benchmark_comparison.png'
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Comparison chart saved  → {out_png}")
