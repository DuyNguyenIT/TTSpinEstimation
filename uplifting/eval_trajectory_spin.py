"""
Evaluation script for Trajectory-to-Spin MLP models
Evaluates velocity and spin prediction on synthetic validation dataset
"""
import os
import sys
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from uplifting.PINN import TrajectoryToSpinMLP, TrajectoryToSpinTrainer
from uplifting.EnhancedTrajectoryMLP import EnhancedTrajectoryMLP
from uplifting.data import TableTennisDataset
from uplifting.transformations import get_transforms
from uplifting.config import TrainConfig
from paths import weights_path

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_trajectory_spin_model(model_type='basic', checkpoint_name='trajectory_spin_best.pt'):
    """
    Load trained Trajectory-to-Spin model from checkpoint
    
    Args:
        model_type: 'basic' or 'enhanced'
        checkpoint_name: Name of checkpoint file
    
    Returns:
        model, trainer (or model if no trainer available)
    """
    checkpoint_dir = os.path.join(weights_path, model_type)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading {model_type} Trajectory-to-Spin model from: {checkpoint_path}")
    
    if model_type == 'basic':
        model = TrajectoryToSpinMLP(window_size=5, hidden_dim=256, num_layers=4)
        trainer = TrajectoryToSpinTrainer(model, device=device)
        trainer.load_checkpoint(checkpoint_path)
        return trainer.model, trainer
    
    elif model_type == 'enhanced':
        model = EnhancedTrajectoryMLP(window_size=5, hidden_dim=256, num_layers=4)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model, None
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def prepare_batch(batch, window_size, device):
    """
    Convert TableTennisDataset batch to model format
    
    Returns:
        trajectory: (B, T, 3)
        gt_velocity: (B, 3)
        gt_spin: (B, 3)
        mask: (B, T)
    """
    r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = batch
    
    r_world = r_world.to(device)        # (B, T, 3)
    mask = mask.to(device)              # (B, T)
    rotation = rotation.to(device)      # (B, 3)
    
    B, T, _ = r_world.shape
    
    # Process each sample
    trajectory_list = []
    for i in range(B):
        valid_frames = mask[i].nonzero(as_tuple=True)[0]
        if len(valid_frames) > 0:
            start_idx = int(valid_frames[0].item())
            end_idx = int(valid_frames[-1].item()) + 1
            trajectory = r_world[i, start_idx:end_idx, :]
        else:
            trajectory = r_world[i, :window_size, :]
        
        # Pad if needed
        if trajectory.shape[0] < window_size:
            pad_frames = window_size - trajectory.shape[0]
            first_frame = trajectory[0:1, :]
            padding = first_frame.expand(pad_frames, 3)
            trajectory = torch.cat([padding, trajectory], dim=0)
        
        trajectory_list.append(trajectory)
    
    # Crop to window_size if needed
    trajectory_batch = []
    for traj in trajectory_list:
        if traj.shape[0] > window_size:
            traj = traj[-window_size:, :]
        trajectory_batch.append(traj)
    
    trajectory_batch = torch.stack(trajectory_batch, dim=0)  # (B, window_size, 3)
    
    # Compute ground truth velocity
    gt_velocity_list = []
    for i in range(B):
        valid_frames = mask[i].nonzero(as_tuple=True)[0]
        if len(valid_frames) > 1:
            start_idx = int(valid_frames[0].item())
            end_idx = int(valid_frames[-1].item()) + 1
            full_traj = r_world[i, start_idx:end_idx, :]
            pos_diff = full_traj[1:] - full_traj[:-1]
            gt_velocity = torch.mean(pos_diff, dim=0)
        else:
            gt_velocity = torch.zeros(3, device=device)
        gt_velocity_list.append(gt_velocity)
    
    gt_velocity = torch.stack(gt_velocity_list, dim=0)  # (B, 3)
    
    # Ground truth spin
    gt_spin = rotation  # (B, 3)
    
    # Mask for batch
    mask_batch = torch.ones(B, window_size, device=device)
    
    return trajectory_batch, gt_velocity, gt_spin, mask_batch


# ============================================================================
# EVALUATION METRICS
# ============================================================================

def compute_metrics(pred, gt, name=''):
    """
    Compute evaluation metrics: MAE, RMSE, correlation
    
    Args:
        pred: (N, 3) predictions
        gt: (N, 3) ground truth
        name: metric name for logging
    
    Returns:
        dict of metrics
    """
    # MAE per axis
    mae_x = torch.mean(torch.abs(pred[:, 0] - gt[:, 0])).item()
    mae_y = torch.mean(torch.abs(pred[:, 1] - gt[:, 1])).item()
    mae_z = torch.mean(torch.abs(pred[:, 2] - gt[:, 2])).item()
    mae_total = torch.mean(torch.sqrt(torch.sum((pred - gt) ** 2, dim=1))).item()
    
    # RMSE per axis
    rmse_x = torch.sqrt(torch.mean((pred[:, 0] - gt[:, 0]) ** 2)).item()
    rmse_y = torch.sqrt(torch.mean((pred[:, 1] - gt[:, 1]) ** 2)).item()
    rmse_z = torch.sqrt(torch.mean((pred[:, 2] - gt[:, 2]) ** 2)).item()
    rmse_total = torch.sqrt(torch.mean(torch.sum((pred - gt) ** 2, dim=1))).item()
    
    # Magnitude error
    pred_mag = torch.norm(pred, dim=1)
    gt_mag = torch.norm(gt, dim=1)
    mag_mae = torch.mean(torch.abs(pred_mag - gt_mag)).item()
    
    # Correlation (per axis)
    def compute_corr(p, g):
        p_centered = p - torch.mean(p)
        g_centered = g - torch.mean(g)
        cov = torch.mean(p_centered * g_centered)
        std_p = torch.std(p)
        std_g = torch.std(g)
        if std_p > 1e-6 and std_g > 1e-6:
            return (cov / (std_p * std_g)).item()
        else:
            return 0.0
    
    corr_x = compute_corr(pred[:, 0], gt[:, 0])
    corr_y = compute_corr(pred[:, 1], gt[:, 1])
    corr_z = compute_corr(pred[:, 2], gt[:, 2])
    
    return {
        'mae_x': mae_x,
        'mae_y': mae_y,
        'mae_z': mae_z,
        'mae_total': mae_total,
        'rmse_x': rmse_x,
        'rmse_y': rmse_y,
        'rmse_z': rmse_z,
        'rmse_total': rmse_total,
        'mag_mae': mag_mae,
        'corr_x': corr_x,
        'corr_y': corr_y,
        'corr_z': corr_z,
    }


# ============================================================================
# MAIN EVALUATION
# ============================================================================

def evaluate_model(model, model_type='basic', num_batches=None):
    """
    Evaluate a Trajectory-to-Spin model
    
    Args:
        model: PyTorch model
        model_type: 'basic' or 'enhanced'
        num_batches: Max batches to evaluate (None = all)
    
    Returns:
        dict of metrics
    """
    print(f"\n{'='*70}")
    print(f"Evaluating {model_type.upper()} Trajectory-to-Spin MLP")
    print(f"{'='*70}")
    
    # Prepare dataset
    config = TrainConfig(lr=1e-4, name='connectstage', size='large', debug=False, folder=None)
    val_transforms = get_transforms(config, 'val')
    valset = TableTennisDataset('val', transforms=val_transforms)
    valloader = torch.utils.data.DataLoader(valset, batch_size=8, shuffle=False, num_workers=0)
    
    all_pred_velocity = []
    all_gt_velocity = []
    all_pred_spin = []
    all_gt_spin = []
    
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(valloader, desc=f"Evaluating ({model_type})")):
            if num_batches is not None and batch_idx >= num_batches:
                break
            
            trajectory, gt_velocity, gt_spin, mask = prepare_batch(batch, window_size=5, device=device)
            
            # Forward pass
            pred_velocity, pred_spin = model(trajectory)
            
            # Collect predictions
            all_pred_velocity.append(pred_velocity.cpu())
            all_gt_velocity.append(gt_velocity.cpu())
            all_pred_spin.append(pred_spin.cpu())
            all_gt_spin.append(gt_spin.cpu())
    
    # Concatenate all
    all_pred_velocity = torch.cat(all_pred_velocity, dim=0)
    all_gt_velocity = torch.cat(all_gt_velocity, dim=0)
    all_pred_spin = torch.cat(all_pred_spin, dim=0)
    all_gt_spin = torch.cat(all_gt_spin, dim=0)
    
    # Compute metrics
    vel_metrics = compute_metrics(all_pred_velocity, all_gt_velocity, 'velocity')
    spin_metrics = compute_metrics(all_pred_spin, all_gt_spin, 'spin')
    
    return {
        'velocity': vel_metrics,
        'spin': spin_metrics,
        'num_samples': len(all_pred_velocity),
    }


def print_results(results, model_type='basic'):
    """Pretty print evaluation results"""
    
    print(f"\n📊 {model_type.upper()} MODEL RESULTS")
    print(f"Total samples: {results['num_samples']}")
    
    # Velocity metrics
    print(f"\n🎯 VELOCITY PREDICTION:")
    vel = results['velocity']
    print(f"  MAE:  {vel['mae_total']:.6f} m")
    print(f"    ├─ X: {vel['mae_x']:.6f} m")
    print(f"    ├─ Y: {vel['mae_y']:.6f} m")
    print(f"    └─ Z: {vel['mae_z']:.6f} m")
    print(f"  RMSE: {vel['rmse_total']:.6f} m")
    print(f"    ├─ X: {vel['rmse_x']:.6f} m")
    print(f"    ├─ Y: {vel['rmse_y']:.6f} m")
    print(f"    └─ Z: {vel['rmse_z']:.6f} m")
    print(f"  Magnitude MAE: {vel['mag_mae']:.6f} m/s")
    print(f"  Correlation:")
    print(f"    ├─ X: {vel['corr_x']:.4f}")
    print(f"    ├─ Y: {vel['corr_y']:.4f}")
    print(f"    └─ Z: {vel['corr_z']:.4f}")
    
    # Spin metrics
    print(f"\n🌀 SPIN PREDICTION:")
    spin = results['spin']
    print(f"  MAE:  {spin['mae_total']:.6f} rad/s")
    print(f"    ├─ X: {spin['mae_x']:.6f} rad/s")
    print(f"    ├─ Y: {spin['mae_y']:.6f} rad/s")
    print(f"    └─ Z: {spin['mae_z']:.6f} rad/s")
    print(f"  RMSE: {spin['rmse_total']:.6f} rad/s")
    print(f"    ├─ X: {spin['rmse_x']:.6f} rad/s")
    print(f"    ├─ Y: {spin['rmse_y']:.6f} rad/s")
    print(f"    └─ Z: {spin['rmse_z']:.6f} rad/s")
    print(f"  Magnitude MAE: {spin['mag_mae']:.6f} rad/s")
    print(f"  Correlation:")
    print(f"    ├─ X: {spin['corr_x']:.4f}")
    print(f"    ├─ Y: {spin['corr_y']:.4f}")
    print(f"    └─ Z: {spin['corr_z']:.4f}")


def main():
    print("\n" + "="*70)
    print("TRAJECTORY-TO-SPIN MLP EVALUATION")
    print("="*70)
    
    results_dict = {}
    
    # Evaluate basic model
    try:
        basic_model, _ = load_trajectory_spin_model('basic', 'trajectory_spin_best.pt')
        results_basic = evaluate_model(basic_model, 'basic')
        print_results(results_basic, 'basic')
        results_dict['basic'] = results_basic
    except FileNotFoundError as e:
        print(f"⚠️  Basic model not found: {e}")
    
    # Evaluate enhanced model
    try:
        enhanced_model, _ = load_trajectory_spin_model('enhanced', 'enhanced_trajectory_best.pt')
        results_enhanced = evaluate_model(enhanced_model, 'enhanced')
        print_results(results_enhanced, 'enhanced')
        results_dict['enhanced'] = results_enhanced
    except FileNotFoundError as e:
        print(f"⚠️  Enhanced model not found: {e}")
    
    # Comparison
    if len(results_dict) > 1:
        print(f"\n{'='*70}")
        print("MODEL COMPARISON")
        print(f"{'='*70}")
        
        basic_vel_mae = results_dict['basic']['velocity']['mae_total']
        enhanced_vel_mae = results_dict['enhanced']['velocity']['mae_total']
        vel_improvement = (basic_vel_mae - enhanced_vel_mae) / basic_vel_mae * 100
        
        basic_spin_mae = results_dict['basic']['spin']['mae_total']
        enhanced_spin_mae = results_dict['enhanced']['spin']['mae_total']
        spin_improvement = (basic_spin_mae - enhanced_spin_mae) / basic_spin_mae * 100
        
        print(f"\n📈 VELOCITY PREDICTION:")
        print(f"  Basic:    {basic_vel_mae:.6f} m")
        print(f"  Enhanced: {enhanced_vel_mae:.6f} m")
        print(f"  Improvement: {vel_improvement:+.1f}%")
        
        print(f"\n🌀 SPIN PREDICTION:")
        print(f"  Basic:    {basic_spin_mae:.6f} rad/s")
        print(f"  Enhanced: {enhanced_spin_mae:.6f} rad/s")
        print(f"  Improvement: {spin_improvement:+.1f}%")
    
    print(f"\n{'='*70}")
    print("✅ Evaluation complete!")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
