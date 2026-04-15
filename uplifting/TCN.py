"""
Temporal Convolutional Network (TCN) for table tennis trajectory prediction
Uses dilated causal convolutions for temporal modeling
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from tqdm import tqdm


# Physics constants (from PINN.py)
GRAVITY = 9.81
BALL_MASS = 0.0027  # kg
BALL_RADIUS = 0.020  # m
DRAG_COEFFICIENT = 0.4


class TCNBlock(nn.Module):
    """Temporal Convolutional Block with dilated convolution and residual connection"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.2):
        super(TCNBlock, self).__init__()
        
        # Padding to maintain temporal causality (no future information leakage)
        padding = (kernel_size - 1) * dilation
        
        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            bias=False
        )
        self.conv1_trim = padding  # Amount to trim after conv
        
        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            bias=False
        )
        
        self.net = nn.Sequential(
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Residual connection with channel matching
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        
    def forward(self, x):
        """
        Args:
            x: (B, C, T) - batch, channels, time
        Returns:
            out: (B, out_channels, T)
        """
        # First conv with causality trim
        out = self.conv1(x)
        out = out[:, :, :-self.conv1_trim] if self.conv1_trim > 0 else out
        
        # Second conv with causality trim
        out = self.conv2(out)
        out = out[:, :, :-self.conv1_trim] if self.conv1_trim > 0 else out
        
        # Apply batch norm and activations
        out = self.net(out)
        
        # Trim input to match output length
        trim_x = x[:, :, -out.size(2):]
        
        # Residual connection
        if self.res_conv is not None:
            trim_x = self.res_conv(trim_x)
        
        return out + trim_x


class TemporalConvolutionalNetwork(nn.Module):
    """
    Temporal Convolutional Network for trajectory prediction
    
    Input: (B, T, 10) - trajectory data [x, y, z, vx, vy, vz, wx, wy, wz, t]
    Output: (B, T, 3) - predicted 3D position at each timestep
    """
    
    def __init__(self, input_dim=10, hidden_dim=128, num_layers=4, num_channels=8, dropout=0.2):
        super(TemporalConvolutionalNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_channels = num_channels
        
        # Input projection: (B, T, input_dim) -> (B, hidden_dim, T)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # TCN blocks with increasing dilation rates (exponential)
        self.tcn_blocks = nn.ModuleList()
        for layer_idx in range(num_layers):
            dilation = 2 ** layer_idx  # Exponential dilation: 1, 2, 4, 8, ...
            in_ch = hidden_dim if layer_idx == 0 else hidden_dim
            out_ch = hidden_dim
            
            self.tcn_blocks.append(
                TCNBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=3,
                    dilation=dilation,
                    dropout=dropout
                )
            )
        
        # Output projection: (B, hidden_dim, T) -> (B, T, 3)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3)  # 3D position output
        )
        
    def forward(self, initial_states, times):
        """
        Args:
            initial_states: (B, 9) - initial [x0, y0, z0, vx0, vy0, vz0, wx0, wy0, wz0]
            times: (B, T) - time at each step
        
        Returns:
            predictions: (B, T, 3) - predicted 3D positions
        """
        B, T = times.shape
        device = times.device
        
        # Expand initial states to match sequence length
        # Add time as 10th dimension: (B, 9) -> (B, T, 10)
        initial_states_expanded = initial_states.unsqueeze(1).expand(B, T, -1)  # (B, T, 9)
        times_expanded = times.unsqueeze(-1)  # (B, T, 1)
        
        # Concatenate: (B, T, 9) + (B, T, 1) = (B, T, 10)
        trajectory_input = torch.cat([initial_states_expanded, times_expanded], dim=-1)
        
        # Project input to hidden dimension: (B, T, 10) -> (B, T, hidden_dim)
        x = self.input_projection(trajectory_input)
        
        # Transpose for conv1d: (B, T, hidden_dim) -> (B, hidden_dim, T)
        x = x.transpose(1, 2)
        
        # Apply TCN blocks
        for tcn_block in self.tcn_blocks:
            x = tcn_block(x)
        
        # Transpose back: (B, hidden_dim, T) -> (B, T, hidden_dim)
        x = x.transpose(1, 2)
        
        # Output projection: (B, T, hidden_dim) -> (B, T, 3)
        predictions = self.output_projection(x)
        
        return predictions


class TCNTrainer:
    """Training manager for TCN model"""
    
    def __init__(self, model, device='cpu', lr=1e-3, weight_decay=1e-5):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        self.criterion = nn.MSELoss()
        self.best_val_loss = float('inf')
        
    def train_step(self, batch):
        """Single training step"""
        self.model.train()
        self.optimizer.zero_grad()
        
        initial_states, times, r_world, mask = batch
        
        # Forward pass
        predictions = self.model(initial_states, times)  # (B, T, 3)
        
        # Compute loss only on valid frames (where mask > 0.5)
        # Expand mask to match prediction shape: (B, T) -> (B, T, 3)
        mask_expanded = mask.unsqueeze(-1).expand_as(predictions).bool()  # (B, T, 3)
        
        # Masked MSE loss
        loss = self.criterion(predictions[mask_expanded], r_world[mask_expanded])
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def validate(self, val_loader):
        """Validation step"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                initial_states, times, r_world, mask = batch
                
                # Forward pass
                predictions = self.model(initial_states, times)
                
                # Expand mask to match prediction shape: (B, T) -> (B, T, 3)
                mask_expanded = mask.unsqueeze(-1).expand_as(predictions).bool()
                loss = self.criterion(predictions[mask_expanded], r_world[mask_expanded])
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        return avg_loss
    
    def save_checkpoint(self, checkpoint_dir, epoch, is_best=False):
        """Save model checkpoint"""
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
        }
        
        filename = f"tcn_epoch_{epoch:04d}.pt"
        filepath = os.path.join(checkpoint_dir, filename)
        torch.save(checkpoint, filepath)
        print(f"✓ Checkpoint saved: {filepath}")
        
        if is_best:
            best_path = os.path.join(checkpoint_dir, "tcn_best.pt")
            torch.save(checkpoint, best_path)
            print(f"✓ Best model saved: {best_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"✓ Checkpoint loaded from epoch {checkpoint['epoch']}")
        return checkpoint


def extract_initial_state(r_world, times):
    """
    Extract initial state [x0, y0, z0, vx0, vy0, vz0, wx0, wy0, wz0] from trajectory
    
    Args:
        r_world: (B, T, 3) - 3D positions
        times: (B, T) - time at each step
    
    Returns:
        initial_states: (B, 9) - initial conditions including estimated velocities
    """
    B, T, _ = r_world.shape
    device = r_world.device
    
    # Initial position
    r0 = r_world[:, 0, :]  # (B, 3)
    
    # Estimate initial velocity from first two frames
    if T > 1:
        dt = times[:, 1] - times[:, 0]  # (B,)
        dt = torch.clamp(dt, min=1e-6)  # Avoid division by zero
        v0 = (r_world[:, 1, :] - r_world[:, 0, :]) / dt.unsqueeze(-1)  # (B, 3)
    else:
        v0 = torch.zeros(B, 3, device=device)
    
    # Estimate initial spin (set to zero - could be improved)
    w0 = torch.zeros(B, 3, device=device)
    
    # Concatenate: [x0, y0, z0, vx0, vy0, vz0, wx0, wy0, wz0]
    initial_states = torch.cat([r0, v0, w0], dim=-1)  # (B, 9)
    
    return initial_states


if __name__ == '__main__':
    # Simple test
    model = TemporalConvolutionalNetwork(
        input_dim=10,
        hidden_dim=128,
        num_layers=4,
        dropout=0.2
    )
    print("✓ TCN model created successfully")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    B, T = 4, 50
    initial_states = torch.randn(B, 9)
    times = torch.linspace(0, 1, T).unsqueeze(0).expand(B, -1)
    
    with torch.no_grad():
        output = model(initial_states, times)
    
    print(f"  Input shapes: initial_states {initial_states.shape}, times {times.shape}")
    print(f"  Output shape: {output.shape}")
    print("✓ Forward pass successful")
