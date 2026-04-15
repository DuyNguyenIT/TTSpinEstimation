"""
Training script for Physics-Informed Neural Network (PINN)
Trains on synthetic table tennis trajectory data with hybrid loss (supervised + physics)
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

from uplifting.PINN import PhysicsInformedMLP, HybridPINNTrainer, extract_initial_state, extract_spin_targets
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
    'num_epochs': 2,                    # Number of training epochs
    'batch_size': 8,                    # Batch size for training
    'learning_rate': 1e-3,              # Adam learning rate
    'hidden_dim': 256,                  # Hidden dimension of PINN
    'num_layers': 4,                    # Number of layers in PINN
    'device': _default_device,          # GPU device or CPU fallback
    'seed': 42,                         # Random seed
    'val_split': 0.1,                   # Validation split ratio
    'checkpoint_interval': 1,           # Save checkpoint every N epochs
    'num_workers': 0,                   # DataLoader workers (0 for debugging)
    'debug': False,                     # Debug mode
    
    # Physics loss weights
    'lambda_gravity': 1.0,              # Gravity constraint weight
    'lambda_smoothness': 0.1,           # Velocity smoothness weight
    'lambda_energy': 0.01,              # Energy conservation weight
    'lambda_continuity': 0.1,           # Trajectory continuity weight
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


def prepare_batch(batch, device):
    """
    Convert batch from dataset to PINN format
    
    Dataset returns tuple:
        (r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext)
    
    PINN expects:
        - initial_states: (B, 9) [x0, y0, z0, vx0, vy0, vz0, ωx0, ωy0, ωz0]
        - times: (B, T) timestamps
        - gt_trajectory: (B, T, 3) ground truth 3D positions
        - mask: (B, T) visibility mask
    """
    # Unpack batch tuple from DataLoader
    r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext = batch
    
    r_world = r_world.to(device)  # (B, T, 3)
    mask = mask.to(device)         # (B, T)
    times = times.to(device)       # (B, T)
    rotation = rotation.to(device) # (B, 3)
    
    # Extract initial state from trajectory
    initial_states = extract_initial_state(r_world, times)  # (B, 9)
    
    # Extract spin targets - replicate rotation across timesteps
    B, T = r_world.shape[:2]
    gt_spin = rotation.unsqueeze(1).expand(B, T, 3)  # (B, T, 3)
    
    return initial_states, times, r_world, gt_spin, mask


# ============================================================================
# TRAINING
# ============================================================================
def train_epoch(trainer, train_loader, epoch, device, config):
    """Train for one epoch"""
    trainer.model.train()
    total_loss = 0.0
    loss_components = {
        'mse': 0.0,
        'gravity': 0.0,
        'smoothness': 0.0,
        'energy': 0.0,
        'continuity': 0.0,
    }
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["num_epochs"]}')
    
    for batch_idx, batch in enumerate(pbar):
        # Prepare batch (now includes spin data)
        initial_states, times, gt_trajectory, gt_spin, mask = prepare_batch(batch, device)
        
        # Training step with physics loss weights
        losses = trainer.train_step(
            initial_states=initial_states,
            times=times,
            gt_trajectory=gt_trajectory,
            gt_spin=gt_spin,
            mask=mask,
            lambda_gravity=config['lambda_gravity'],
            lambda_smoothness=config['lambda_smoothness'],
            lambda_energy=config['lambda_energy'],
            lambda_continuity=config['lambda_continuity'],
        )
        
        # Accumulate losses
        total_loss += losses['total']
        for key in loss_components:
            if key in losses:
                loss_components[key] += losses[key]
        
        # Update progress bar
        pbar.set_postfix({
            'total_loss': losses['total'],
            'mse': losses['mse'],
            'gravity': losses['gravity'],
        })
    
    # Average losses
    num_batches = len(train_loader)
    avg_loss = total_loss / num_batches
    for key in loss_components:
        loss_components[key] /= num_batches
    
    print(f"\n[Epoch {epoch+1}] Training Summary:")
    print(f"  Total Loss:       {avg_loss:.6f}")
    for key, val in loss_components.items():
        print(f"  Loss ({key}):    {val:.6f}")
    
    return avg_loss, loss_components


def validate(trainer, val_loader, epoch, device, config):
    """Validate model"""
    trainer.model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for batch in pbar:
            # Prepare batch (now includes spin data)
            initial_states, times, gt_trajectory, gt_spin, mask = prepare_batch(batch, device)
            
            # Validation step
            losses = trainer.validate(
                initial_states=initial_states,
                times=times,
                gt_trajectory=gt_trajectory,
                gt_spin=gt_spin,
                mask=mask,
            )
            
            total_loss += losses.get('mse_pos', 0.0)
    
    avg_loss = total_loss / len(val_loader)
    print(f"[Epoch {epoch+1}] Validation Loss: {avg_loss:.6f}\n")
    
    return avg_loss


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================
def main():
    """Main training function"""
    print("=" * 80)
    print("PINN Training with Synthetic Table Tennis Data")
    print("=" * 80)
    device = CONFIG['device']
    print(f"Device: {device}")
    if 'cuda' in device and not torch.cuda.is_available():
        print("⚠ WARNING: CUDA requested but not available, falling back to CPU")
        device = 'cpu'
        CONFIG['device'] = 'cpu'
    print(f"Epochs: {CONFIG['num_epochs']}")
    print(f"Batch Size: {CONFIG['batch_size']}")
    print(f"Physics Loss Weights:")
    print(f"  λ_gravity:     {CONFIG['lambda_gravity']}")
    print(f"  λ_smoothness:  {CONFIG['lambda_smoothness']}")
    print(f"  λ_energy:      {CONFIG['lambda_energy']}")
    print(f"  λ_continuity:  {CONFIG['lambda_continuity']}")
    print("=" * 80 + "\n")
    
    # Setup random seed
    g = setup_seed(CONFIG['seed'])
    
    # Load dataset
    print("Loading synthetic dataset...")
    trainset = TableTennisDataset(mode='train')
    valset = TableTennisDataset(mode='val')
    print(f"  Train samples: {len(trainset)}")
    print(f"  Val samples:   {len(valset)}\n")
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        trainset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        worker_init_fn=seed_worker,
        generator=g
    )
    
    val_loader = torch.utils.data.DataLoader(
        valset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        worker_init_fn=seed_worker,
        generator=g
    )
    
    # Initialize model and trainer
    print("Creating PINN model...")
    device = CONFIG['device']
    model = PhysicsInformedMLP(
        hidden_dim=CONFIG['hidden_dim'],
        num_layers=CONFIG['num_layers']
    )
    trainer = HybridPINNTrainer(model, device=device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {param_count:,}\n")
    
    # Training loop
    best_val_loss = float('inf')
    train_loss_history = []
    val_loss_history = []
    
    for epoch in range(CONFIG['num_epochs']):
        # Train
        train_loss, train_components = train_epoch(
            trainer, train_loader, epoch, device, CONFIG
        )
        train_loss_history.append(train_loss)
        
        # Validate
        val_loss = validate(trainer, val_loader, epoch, device, CONFIG)
        val_loss_history.append(val_loss)
        
        # Save checkpoint
        if (epoch + 1) % CONFIG['checkpoint_interval'] == 0:
            checkpoint_path = trainer.save_checkpoint(
                epoch=epoch,
                loss_history=train_loss_history,
                model_name='pinn'
            )
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"✓ New best model! Val Loss: {val_loss:.6f}\n")
            best_checkpoint_path = trainer.save_checkpoint(
                epoch=epoch,
                loss_history=train_loss_history,
                model_name='pinn',
                save_dir=os.path.join(weights_path, 'pinn_best')
            )
    
    # Summary
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    print(f"Checkpoint directory: {os.path.join(weights_path, 'pinn')}")
    print(f"Best model directory: {os.path.join(weights_path, 'pinn_best')}")
    print("=" * 80)


if __name__ == '__main__':
    main()
