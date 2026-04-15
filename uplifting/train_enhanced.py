"""
Training script for Enhanced Trajectory-to-Spin MLP
Uses richer physics-inspired features (velocity, acceleration, curvature, spin signature)

This is an improved version with better feature engineering than basic TrajectoryToSpinMLP
"""
import os
import sys
import torch
import numpy as np
import random
from tqdm import tqdm
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from uplifting.EnhancedTrajectoryMLP import EnhancedTrajectoryMLP
from uplifting.PINN import TrajectoryToSpinTrainer
from uplifting.data import TableTennisDataset
from uplifting.helper import seed_worker
from paths import logs_path, weights_path


# ============================================================================
# CONFIGURATION
# ============================================================================
# Auto-detect CUDA availability
_cuda_available = torch.cuda.is_available()
_default_device = 'cuda:0' if _cuda_available else 'cpu'

CONFIG = {
    'num_epochs': 150,                  # Number of training epochs (increased for convergence)
    'batch_size': 8,                    # Batch size for training
    'learning_rate': 1e-3,              # Adam learning rate
    'hidden_dim': 256,                  # Hidden dimension of MLP
    'num_layers': 4,                    # Number of layers
    'window_size': 5,                   # Trajectory window size for analysis
    'dt': 0.02,                         # Time step between frames (50 Hz)
    'device': _default_device,          # GPU device or CPU fallback
    'seed': 42,                         # Random seed
    'checkpoint_interval': 5,           # Save checkpoint every N epochs
    'num_workers': 0,                   # DataLoader workers (0 for debugging)
    
    # Loss weights - SUPERVISED REGRESSION
    'lambda_spin': 1.0,                 # Spin loss weight
    'lambda_velocity_consistency': 0.5, # Velocity should match trajectory derivatives
}


# ============================================================================
# SETUP
# ============================================================================
def setup_seed(seed):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def prepare_batch(batch, window_size, device):
    """
    Convert batch from dataset to EnhancedTrajectoryMLP format
    
    Dataset returns tuple:
        (r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext)
        where:
        - r_img: (B, 50, 2) - 2D image coordinates
        - mask: (B, 50) - bool mask for valid frames
        - r_world: (B, 50, 3) - 3D world coordinates
        - rotation: (B, 3) - angular velocity (constant over trajectory)
        - times: (B, 50) - timestamps
    
    EnhancedTrajectoryMLP expects:
        - trajectory: (B, T, 3) - full 3D trajectory (will auto-crop to window_size)
        - gt_velocity: (B, 3) - ground truth linear velocity
        - gt_spin: (B, 3) - ground truth angular velocity
        - mask: (B, T) - visibility mask
    """
    # Unpack batch tuple from DataLoader
    r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = batch
    
    r_world = r_world.to(device)        # (B, 50, 3)
    mask = mask.to(device)              # (B, 50)
    rotation = rotation.to(device)      # (B, 3)
    
    # Get trajectory: crop to only valid frames (where mask == True)
    B, T, _ = r_world.shape
    
    # Find actual trajectory length for each sample (number of valid frames)
    trajectory_list = []
    for i in range(B):
        valid_frames = mask[i].nonzero(as_tuple=True)[0]  # Indices where mask is True
        if len(valid_frames) > 0:
            # Take trajectory from first valid frame to last valid frame
            start_idx = int(valid_frames[0].item())
            end_idx = int(valid_frames[-1].item()) + 1
            trajectory = r_world[i, start_idx:end_idx, :]  # (T_actual, 3)
        else:
            # Fallback: use first window_size frames
            trajectory = r_world[i, :window_size, :]
        
        # Ensure we have at least window_size frames, pad if needed
        if trajectory.shape[0] < window_size:
            pad_frames = window_size - trajectory.shape[0]
            first_frame = trajectory[0:1, :]
            padding = first_frame.expand(pad_frames, 3)
            trajectory = torch.cat([padding, trajectory], dim=0)
        
        trajectory_list.append(trajectory)
    
    # Stack all trajectories (different lengths possible, so batch later)
    # For now, use the first trajectory's length
    # Actually, to batch, all must be same length. Let's take last window_size frames
    trajectory_batch = []
    for i in range(B):
        traj = trajectory_list[i]
        if traj.shape[0] > window_size:
            traj = traj[-window_size:, :]  # Take last window_size frames
        trajectory_batch.append(traj)
    
    # Pad all trajectories to window_size
    trajectory_batch_padded = []
    for traj in trajectory_batch:
        if traj.shape[0] < window_size:
            pad_frames = window_size - traj.shape[0]
            first_frame = traj[0:1, :]
            padding = first_frame.expand(pad_frames, 3)
            traj = torch.cat([padding, traj], dim=0)
        trajectory_batch_padded.append(traj)
    
    trajectory_batch = torch.stack(trajectory_batch_padded, dim=0)  # (B, window_size, 3)
    
    # Compute ground truth velocity from full trajectory
    gt_velocity_list = []
    for i in range(B):
        valid_frames = mask[i].nonzero(as_tuple=True)[0]
        if len(valid_frames) > 1:
            # Position differences between valid frames
            start_idx = int(valid_frames[0].item())
            end_idx = int(valid_frames[-1].item()) + 1
            full_traj = r_world[i, start_idx:end_idx, :]  # (T_actual, 3)
            pos_diff = full_traj[1:] - full_traj[:-1]  # (T_actual-1, 3)
            gt_velocity = torch.mean(pos_diff, dim=0)  # (3,)
        else:
            gt_velocity = torch.zeros(3, device=device)
        gt_velocity_list.append(gt_velocity)
    
    gt_velocity = torch.stack(gt_velocity_list, dim=0)  # (B, 3)
    
    # Ground truth spin: CONSTANT over trajectory window
    gt_spin = rotation  # (B, 3)
    
    # Create mask for the batch (all valid since we processed)
    mask_batch = torch.ones(B, window_size, device=device)
    
    return trajectory_batch, gt_velocity, gt_spin, mask_batch


# ============================================================================
# TRAINING
# ============================================================================
def train_epoch(trainer, train_loader, epoch, device, config):
    """Train for one epoch"""
    trainer.model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['num_epochs']}")
    
    for batch in pbar:
        # Prepare batch
        trajectory, gt_velocity, gt_spin, mask = prepare_batch(
            batch, config['window_size'], device
        )
        
        # Training step with physics guidance
        losses = trainer.train_step(
            trajectory,
            gt_velocity,
            gt_spin,
            mask,
            dt=config.get('dt', 0.02),
            lambda_spin=config.get('lambda_spin', 1.0),
            lambda_velocity_consistency=config.get('lambda_velocity_consistency', 0.5),
        )
        
        total_loss += losses['total']
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            "loss": f"{losses['total']:.6f}",
            "vel": f"{losses['mse_velocity']:.6f}",
            "spin": f"{losses['mse_spin']:.6f}",
        })
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate_epoch(trainer, val_loader, epoch, device, config):
    """Validate for one epoch"""
    trainer.model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Val Epoch {epoch+1}/{config['num_epochs']}")
        
        for batch in pbar:
            # Prepare batch
            trajectory, gt_velocity, gt_spin, mask = prepare_batch(
                batch, config['window_size'], device
            )
            
            # Validation step
            pred_velocity, pred_spin = trainer.model(trajectory, dt=config.get('dt', 0.02))
            
            # Compute supervised losses
            mse_velocity = torch.mean((pred_velocity - gt_velocity) ** 2)
            mse_spin = torch.mean((pred_spin - gt_spin) ** 2)
            
            # Compute velocity consistency
            from uplifting.PINN import velocity_trajectory_consistency_loss
            
            velocity_consistency = velocity_trajectory_consistency_loss(
                trajectory[:, -config['window_size']:, :], pred_velocity, mask, dt=config.get('dt', 0.02)
            )
            
            # Total loss
            loss = (
                mse_velocity +
                config.get('lambda_spin', 1.0) * mse_spin +
                config.get('lambda_velocity_consistency', 0.5) * velocity_consistency
            )
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss:.6f}",
                "vel": f"{mse_velocity:.6f}",
                "spin": f"{mse_spin:.6f}",
            })
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================
def main():
    # Setup
    print("Setting up training environment...")
    generator = setup_seed(CONFIG['seed'])
    device = CONFIG['device']
    
    print(f"Using device: {device}")
    
    # Create model
    print(f"Creating Enhanced Trajectory-to-Spin MLP (window_size={CONFIG['window_size']})...")
    model = EnhancedTrajectoryMLP(
        window_size=CONFIG['window_size'],
        hidden_dim=CONFIG['hidden_dim'],
        num_layers=CONFIG['num_layers']
    )
    
    # Create trainer (reuse from PINN module)
    trainer = TrajectoryToSpinTrainer(model, device=device)
    
    # Load datasets
    print("Loading training dataset...")
    try:
        train_dataset = TableTennisDataset(mode='train', transforms=None)
        print(f"Loaded {len(train_dataset)} training samples")
    except Exception as e:
        print(f"Error loading training dataset: {e}")
        print("Make sure you have extracted the synthetic dataset first.")
        return
    
    print("Loading validation dataset...")
    try:
        val_dataset = TableTennisDataset(mode='val', transforms=None)
        print(f"Loaded {len(val_dataset)} validation samples")
    except Exception as e:
        print(f"Error loading validation dataset: {e}")
        return
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        worker_init_fn=seed_worker,
        generator=generator,
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
    )
    
    # Training loop
    print(f"\nStarting training for {CONFIG['num_epochs']} epochs...")
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    
    for epoch in range(CONFIG['num_epochs']):
        # Train
        train_loss = train_epoch(trainer, train_loader, epoch, device, CONFIG)
        train_losses.append(train_loss)
        
        # Validate
        val_loss = validate_epoch(trainer, val_loader, epoch, device, CONFIG)
        val_losses.append(val_loss)
        
        # Log
        print(f"Epoch {epoch+1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")
        
        # Save checkpoint
        if (epoch + 1) % CONFIG['checkpoint_interval'] == 0:
            ckpt_path = trainer.save_checkpoint(
                epoch, train_losses, model_name='enhanced_trajectory'
            )
            print(f"  Saved checkpoint: {ckpt_path}")
        
        # Update learning rate
        trainer.scheduler.step()
        
        # Track best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = trainer.save_checkpoint(
                epoch, train_losses, model_name='enhanced_trajectory_best'
            )
            print(f"  New best model! Val loss: {val_loss:.6f}")
    
    print("\nTraining complete!")
    
    # Save final model
    final_path = trainer.save_checkpoint(
        CONFIG['num_epochs'] - 1, train_losses, model_name='enhanced_trajectory_final'
    )
    print(f"Final model saved: {final_path}")


if __name__ == '__main__':
    main()
