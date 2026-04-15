"""
Training script for Trajectory-to-Spin MLP
Takes trajectory positions as input, outputs velocity and spin estimates

⚠️  Note: This is NOT a true Physics-Informed Neural Network
This is supervised regression with physics-guided input features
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

from uplifting.PINN import TrajectoryToSpinMLP, TrajectoryToSpinTrainer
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
    'num_epochs': 50,                   # Number of training epochs
    'batch_size': 8,                    # Batch size for training
    'learning_rate': 1e-3,              # Adam learning rate
    'hidden_dim': 256,                  # Hidden dimension of MLP
    'num_layers': 4,                    # Number of layers
    'window_size': 5,                   # Trajectory window size for analysis
    'dt': 0.02,                         # Time step between frames (50 Hz)
    'device': _default_device,          # GPU device or CPU fallback
    'seed': 42,                         # Random seed
    'val_split': 0.1,                   # Validation split ratio
    'checkpoint_interval': 5,           # Save checkpoint every N epochs
    'num_workers': 0,                   # DataLoader workers (0 for debugging)
    'debug': False,                     # Debug mode
    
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
    Convert batch from dataset to PINN v2 format
    
    Dataset returns tuple:
        (r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext)
    
    PINN v2 expects:
        - trajectory: (B, T, 3) trajectory window (last 5 positions)
        - gt_velocity: (B, 3) ground truth velocity (single value for trajectory)
        - gt_spin: (B, 3) ground truth spin (single value - spin doesn't change in 0.1s window)
        - mask: (B, T) visibility mask
    
    Physics model: Spin is approximately constant over short windows (5 frames = 0.1s)
    because spin decay is ~2-3% per frame, so ~10% over 5 frames is negligible.
    """
    # Unpack batch tuple from DataLoader
    r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = batch
    
    r_world = r_world.to(device)        # (B, T, 3)
    mask = mask.to(device)              # (B, T)
    times = times.to(device)            # (B, T)
    rotation = rotation.to(device)      # (B, 3) - angular velocity (spin)
    
    # Extract trajectory window (use last `window_size` frames)
    # If trajectory is shorter than window_size, use what we have
    window = r_world[:, -window_size:, :]  # (B, window_size, 3)
    
    # Compute ground truth velocity from trajectory differences
    B, T, _ = r_world.shape
    if T > 1:
        # Average velocity from position changes in the sequence
        pos_diff = r_world[:, 1:] - r_world[:, :-1]  # (B, T-1, 3)
        gt_velocity = torch.mean(pos_diff, dim=1)  # (B, 3)
    else:
        # Edge case: single frame, assume zero velocity
        gt_velocity = torch.zeros(B, 3, device=device)
    
    # Ground truth spin: CONSTANT over trajectory window
    # For short windows (5 frames = 0.1s), spin decay is negligible
    # So we use the same spin value for the entire trajectory
    gt_spin = rotation  # (B, 3) - NOT replicated
    
    return window, gt_velocity, gt_spin, mask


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
        # Prepare batch in new format
        trajectory, gt_velocity, gt_spin, mask = prepare_batch(
            batch, config['window_size'], device
        )
        
        # Training step with physics guidance (velocity consistency)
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
            pred_velocity, pred_spin = trainer.model(trajectory)
            
            # Compute supervised losses
            mse_velocity = torch.mean((pred_velocity - gt_velocity) ** 2)
            mse_spin = torch.mean((pred_spin - gt_spin) ** 2)
            
            # Compute velocity consistency
            from uplifting.PINN import velocity_trajectory_consistency_loss
            
            velocity_consistency = velocity_trajectory_consistency_loss(
                trajectory, pred_velocity, mask, dt=config.get('dt', 0.02)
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
    print(f"Creating trajectory-to-spin MLP (window_size={CONFIG['window_size']})...")
    model = TrajectoryToSpinMLP(
        window_size=CONFIG['window_size'],
        hidden_dim=CONFIG['hidden_dim'],
        num_layers=CONFIG['num_layers']
    )
    
    # Create trainer
    trainer = TrajectoryToSpinTrainer(model, device=device)
    
    # Load dataset
    print("Loading dataset...")
    try:
        dataset = TableTennisDataset(
            track_type='synthetic',
            normalize=True,
            min_length=CONFIG['window_size'] + 1,  # Need at least window_size frames
            debug=CONFIG['debug']
        )
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Make sure you have extracted the synthetic dataset first.")
        return
    
    # Split into train/val
    total_size = len(dataset)
    val_size = int(total_size * CONFIG['val_split'])
    train_size = total_size - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=generator
    )
    
    print(f"Train size: {train_size}, Val size: {val_size}")
    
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
                epoch, train_losses, model_name='trajectory_spin'
            )
            print(f"  Saved checkpoint: {ckpt_path}")
        
        # Update learning rate
        trainer.scheduler.step()
        
        # Track best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = trainer.save_checkpoint(
                epoch, train_losses, model_name='trajectory_spin_best'
            )
            print(f"  New best model! Val loss: {val_loss:.6f}")
    
    print("\nTraining complete!")
    
    # Save final model
    final_path = trainer.save_checkpoint(
        CONFIG['num_epochs'] - 1, train_losses, model_name='pinn_v2_final'
    )
    print(f"Final model saved: {final_path}")


if __name__ == '__main__':
    main()
