"""
Training script for Temporal Convolutional Network (TCN) on synthetic table tennis data
"""

import os
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path

from uplifting.TCN import TemporalConvolutionalNetwork, TCNTrainer, extract_initial_state
from uplifting.config import TrainConfig
from uplifting.data import TableTennisDataset
from uplifting.transformations import get_transforms
from paths import weights_path


def prepare_batch(batch, device):
    """
    Convert TableTennisDataset batch to TCN format
    
    TableTennisDataset returns: r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext
    """
    r_img = batch[0].to(device)          # (B, T, 2) - not used by TCN
    table_img = batch[1].to(device)      # (B, 13, 3) - not used by TCN
    mask = batch[2].to(device)           # (B, T)
    r_world = batch[3].to(device)        # (B, T, 3)
    times = batch[5].to(device)          # (B, T)
    
    # Extract initial state from first frame
    initial_states = extract_initial_state(r_world, times)  # (B, 9)
    
    return (initial_states, times, r_world, mask)


def train_epoch(tcn_trainer, train_loader, device):
    """
    Train for one epoch
    """
    losses = []
    with tqdm(train_loader, desc="Training", leave=False) as pbar:
        for batch in train_loader:
            batch_data = prepare_batch(batch, device)
            loss = tcn_trainer.train_step(batch_data)
            losses.append(loss)
            pbar.update(1)
            pbar.set_postfix({"loss": f"{loss:.6f}"})
    
    return np.mean(losses)


def validate(tcn_trainer, val_loader, device):
    """
    Validate on validation set
    """
    tcn_trainer.model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            batch_data = prepare_batch(batch, device)
            initial_states, times, r_world, mask = batch_data
            
            # Forward pass
            predictions = tcn_trainer.model(initial_states, times)  # (B, T, 3)
            
            # Expand mask to match prediction shape: (B, T) -> (B, T, 3)
            mask_expanded = mask.unsqueeze(-1).expand_as(predictions).bool()
            loss = tcn_trainer.criterion(predictions[mask_expanded], r_world[mask_expanded])
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0
    return avg_loss


def main():
    """
    Main training function
    """
    # Configuration - TrainConfig requires: lr, name, size, debug, folder
    config = TrainConfig(
        lr=1e-3,
        name='connectstage',
        size='large',
        debug=True,
        folder='tcn_training'
    )
    num_epochs = 50
    batch_size = 8
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    print("\n📦 Creating TCN model...")
    model = TemporalConvolutionalNetwork(
        input_dim=10,
        hidden_dim=128,
        num_layers=4,
        num_channels=8,
        dropout=0.2
    )
    print(f"✓ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer
    tcn_trainer = TCNTrainer(model, device=device, lr=config.lr)
    
    # Prepare datasets
    print("\n📊 Loading datasets...")
    val_transforms = get_transforms(config, 'val')
    
    trainset = TableTennisDataset('train', transforms=val_transforms)
    valset = TableTennisDataset('val', transforms=val_transforms)
    
    train_loader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"✓ Training samples: {len(trainset)}")
    print(f"✓ Validation samples: {len(valset)}")
    print(f"✓ Batch size: {batch_size}")
    print(f"✓ Training batches per epoch: {len(train_loader)}")
    
    # Training loop
    print("\n" + "="*70)
    print("TRAINING TCN MODEL")
    print("="*70)
    
    checkpoint_dir = os.path.join(weights_path, 'tcn')
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(tcn_trainer, train_loader, device)
        print(f"  Train Loss: {train_loss:.6f}")
        
        # Validate
        val_loss = validate(tcn_trainer, val_loader, device)
        print(f"  Val Loss:   {val_loss:.6f}")
        
        # Scheduler step
        tcn_trainer.scheduler.step(val_loss)
        
        # Save checkpoint
        is_best = val_loss < tcn_trainer.best_val_loss
        if is_best:
            tcn_trainer.best_val_loss = val_loss
            print(f"  ✓ New best validation loss: {val_loss:.6f}")
        
        tcn_trainer.save_checkpoint(checkpoint_dir, epoch, is_best=is_best)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Best model saved to: {checkpoint_dir}/tcn_best.pt")
    print(f"Final checkpoint: {checkpoint_dir}/tcn_epoch_{num_epochs-1:04d}.pt")


if __name__ == '__main__':
    main()
