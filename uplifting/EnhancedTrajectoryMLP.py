"""
Enhanced Trajectory-to-Spin MLP
================================

Improved version that extracts richer physics-inspired features from trajectory
before feeding to MLP for velocity + spin estimation.

⚠️  Still NOT a true Physics-Informed Neural Network
This is SUPERVISED REGRESSION with enhanced input features.
"""
import torch
import torch.nn as nn
from typing import Tuple, Dict
import numpy as np


class EnhancedFeatureExtractor:
    """Extract physics-informed features from trajectory"""
    
    @staticmethod
    def compute_velocity(trajectory: torch.Tensor, dt: float = 0.02) -> torch.Tensor:
        """
        Compute velocity from position differences
        
        Args:
            trajectory: (B, T, 3) - positions
            dt: time step
        
        Returns:
            (B, T-1, 3) - velocity vectors
        """
        pos_diff = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
        velocity = pos_diff / dt
        return velocity
    
    @staticmethod
    def compute_acceleration(trajectory: torch.Tensor, dt: float = 0.02) -> torch.Tensor:
        """
        Compute acceleration from velocity differences
        
        Args:
            trajectory: (B, T, 3)
            dt: time step
        
        Returns:
            (B, T-2, 3) - acceleration vectors
        """
        velocity = EnhancedFeatureExtractor.compute_velocity(trajectory, dt)
        accel_diff = torch.diff(velocity, dim=1)  # (B, T-2, 3)
        acceleration = accel_diff / dt
        return acceleration
    
    @staticmethod
    def compute_curvature(trajectory: torch.Tensor) -> torch.Tensor:
        """
        Compute trajectory curvature (scalar at each point)
        High curvature = high spin effect
        
        Args:
            trajectory: (B, T, 3)
        
        Returns:
            (B, T-2) - curvature magnitudes
        """
        # Compute unit tangent vectors
        pos_diff = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
        tangent = pos_diff / (torch.norm(pos_diff, dim=-1, keepdim=True) + 1e-6)  # (B, T-1, 3)
        
        # Change in tangent = curvature
        tangent_diff = torch.diff(tangent, dim=1)  # (B, T-2, 3)
        curvature = torch.norm(tangent_diff, dim=-1)  # (B, T-2)
        
        return curvature
    
    @staticmethod
    def compute_spin_signature(trajectory: torch.Tensor, dt: float = 0.02) -> torch.Tensor:
        """
        Compute combined spin signature features
        
        Includes:
        1. Trajectory curvature in lateral directions (xy-plane deflection)
        2. Vertical deviation from gravity parabola
        3. Energy dissipation pattern
        
        Args:
            trajectory: (B, T, 3)
            dt: time step
        
        Returns:
            (B, F) - F = derived spin-indicator features
        """
        B, T, _ = trajectory.shape
        device = trajectory.device
        
        features = []
        
        # Feature 1: Lateral curvature in xy-plane (most affected by sidespin)
        xy_plane = trajectory[:, :, :2]  # (B, T, 2)
        pos_diff_xy = torch.diff(xy_plane, dim=1)  # (B, T-1, 2)
        tangent_xy = pos_diff_xy / (torch.norm(pos_diff_xy, dim=-1, keepdim=True) + 1e-6)
        tangent_diff_xy = torch.diff(tangent_xy, dim=1)  # (B, T-2, 2)
        curvature_xy = torch.norm(tangent_diff_xy, dim=-1)  # (B, T-2)
        features.append(torch.mean(curvature_xy, dim=1, keepdim=True))  # (B, 1)
        
        # Feature 2: Vertical curvature (affected by topspin)
        z = trajectory[:, :, 2]  # (B, T)
        dz = torch.diff(z, dim=1)  # (B, T-1)
        d2z = torch.diff(dz, dim=1)  # (B, T-2)
        vertical_accel = d2z / (dt ** 2)
        expected_vertical_accel = -9.81  # gravity
        vertical_deviation = torch.abs(vertical_accel - expected_vertical_accel)
        features.append(torch.mean(vertical_deviation, dim=1, keepdim=True))  # (B, 1)
        
        # Feature 3: Speed decay (air resistance + spin drag)
        speed = torch.norm(pos_diff_xy, dim=-1)  # (B, T-1)
        speed_change = torch.diff(speed, dim=1)  # (B, T-2)
        features.append(torch.mean(torch.abs(speed_change), dim=1, keepdim=True))  # (B, 1)
        
        # Feature 4: Curvature in z-direction
        if T >= 3:
            z_curvature = torch.abs(d2z)  # (B, T-2)
            features.append(torch.mean(z_curvature, dim=1, keepdim=True))  # (B, 1)
        else:
            features.append(torch.zeros(B, 1, device=device))
        
        return torch.cat(features, dim=1)  # (B, 4)


class EnhancedTrajectoryMLP(nn.Module):
    """
    Enhanced MLP for trajectory → velocity + spin
    
    Extracts richer physics-inspired features:
    - Explicit velocity vectors
    - Explicit acceleration vectors
    - Trajectory curvature
    - Spin signature indicators
    
    ⚠️  Still NOT a true PINN - no physics loss or ODE solver
    This is SUPERVISED REGRESSION with better feature engineering
    """
    
    def __init__(self, window_size: int = 5, hidden_dim: int = 256, num_layers: int = 4):
        super(EnhancedTrajectoryMLP, self).__init__()
        
        self.window_size = window_size
        
        # Input features (computed from window_size trajectory frames):
        # - Positions: window_size * 3
        # - Velocities: (window_size-1) * 3
        # - Accelerations: (window_size-2) * 3
        # - Curvature: (window_size-2)
        # - Spin signature: 4
        # IMPORTANT: forward() expects T == window_size (or will auto-crop to last window_size frames)
        
        input_dim = (
            window_size * 3 +           # positions
            (window_size - 1) * 3 +     # velocities
            (window_size - 2) * 3 +     # accelerations
            (window_size - 2) +         # curvatures
            4                           # spin signature
        )
        output_dim = 6  # velocity (3) + spin (3)
        
        layers = []
        prev_dim = input_dim
        
        for _ in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        self.feature_extractor = EnhancedFeatureExtractor()
    
    def forward(self, trajectory: torch.Tensor, dt: float = 0.02) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            trajectory: (B, T, 3) - trajectory window
                        NOTE: T must >= self.window_size, will use last window_size frames if T > window_size
            dt: time step
        
        Returns:
            velocity: (B, 3)
            spin: (B, 3)
        """
        B, T, _ = trajectory.shape
        
        # Validate/adjust window size
        if T > self.window_size:
            # Use last window_size frames
            trajectory = trajectory[:, -self.window_size:, :]
            T = self.window_size
        elif T < self.window_size:
            raise ValueError(
                f"Trajectory too short: got T={T} frames, need at least {self.window_size}. "
                f"Cannot estimate with insufficient temporal context."
            )
        # If T == window_size, use as-is
        
        # Extract features
        features = []
        
        # 1. Positions (flattened window)
        pos_flat = trajectory.reshape(B, -1)  # (B, T*3)
        features.append(pos_flat)
        
        # 2. Velocities
        if T >= 2:
            velocities = self.feature_extractor.compute_velocity(trajectory, dt)  # (B, T-1, 3)
            vel_flat = velocities.reshape(B, -1)  # (B, (T-1)*3)
            features.append(vel_flat)
        
        # 3. Accelerations
        if T >= 3:
            accelerations = self.feature_extractor.compute_acceleration(trajectory, dt)  # (B, T-2, 3)
            accel_flat = accelerations.reshape(B, -1)  # (B, (T-2)*3)
            features.append(accel_flat)
        
        # 4. Curvature
        if T >= 3:
            curvature = self.feature_extractor.compute_curvature(trajectory)  # (B, T-2)
            features.append(curvature)
        
        # 5. Spin signature
        spin_sig = self.feature_extractor.compute_spin_signature(trajectory, dt)  # (B, 4)
        features.append(spin_sig)
        
        # Concatenate all features
        all_features = torch.cat(features, dim=1)
        
        # Forward pass
        output = self.network(all_features)  # (B, 6)
        
        # Split output
        velocity = output[:, :3]  # (B, 3)
        spin = output[:, 3:6]  # (B, 3)
        
        return velocity, spin


if __name__ == '__main__':
    import torch
    
    # Test
    model = EnhancedTrajectoryMLP(window_size=5, hidden_dim=256, num_layers=4)
    
    B, T = 8, 5
    trajectory = torch.randn(B, T, 3)
    
    velocity, spin = model(trajectory, dt=0.02)
    print(f"Input: {trajectory.shape}")
    print(f"Output velocity: {velocity.shape}")
    print(f"Output spin: {spin.shape}")
    print("✓ Enhanced model works!")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
