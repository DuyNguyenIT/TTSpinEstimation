"""
Physics-Informed Neural Network (PINN) for Table Tennis Trajectory Prediction
Hybrid approach: Combines supervised learning with physics constraints
"""
import torch
import torch.nn as nn
import numpy as np
import os
from typing import Tuple, Dict, List
from pathlib import Path
from paths import weights_path


# ============================================================================
# PHYSICS CONSTANTS
# ============================================================================
GRAVITY = 9.81  # m/s²
AIR_DENSITY = 1.225  # kg/m³
BALL_MASS = 0.0027  # kg (2.7g)
BALL_RADIUS = 0.020  # m (20mm)
DRAG_COEFFICIENT = 0.4


# ============================================================================
# PHYSICS LOSS TERMS FOR TRAJECTORY CONSTRAINTS
# ============================================================================
# NOTE: These are NOT used by PINN v2 (velocity+spin estimator)
# They are kept for reference/future trajectory prediction tasks
# PINN v2 uses supervised losses only with physics guidance via trajectory analysis
#
# For a true PINN spin estimator, we would need:
# - Forward physics simulation (velocity + spin → trajectory)
# - Compare simulated vs observed trajectory
# (Currently: supervised regression is sufficient)

def gravity_loss(trajectory: torch.Tensor, times: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Enforce gravity constraint: d²z/dt² = -g
    
    Args:
        trajectory: (B, T, 3) - 3D positions
        times: (B, T) - timestamps
        mask: (B, T) - visibility mask
    
    Returns:
        Loss value enforcing gravity
    """
    B, T, _ = trajectory.shape
    
    # Only compute where ball is visible (mask=1)
    valid_positions = trajectory[mask.bool()]  # (valid_count, 3)
    
    if T < 3:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Compute second derivative of z coordinate (vertical)
    z = trajectory[:, :, 2]  # (B, T)
    
    # d²z/dt²
    dz_dt = torch.diff(z, dim=1)  # (B, T-1)
    d2z_dt2 = torch.diff(dz_dt, dim=1)  # (B, T-2)
    
    # dt between frames (assume constant)
    dt = torch.mean(torch.diff(times[mask.bool()]))
    
    # Expected acceleration: -g
    expected_accel = -GRAVITY * (dt ** 2)
    
    # Loss: difference from expected gravity acceleration
    gravity_constraint = torch.abs(d2z_dt2 - expected_accel)
    gravity_loss_val = torch.mean(gravity_constraint * mask[:, 2:].float())
    
    return gravity_loss_val


def velocity_smoothness_loss(trajectory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Enforce smooth velocity changes (minimize jerk)
    
    Args:
        trajectory: (B, T, 3) - 3D positions
        mask: (B, T) - visibility mask
    
    Returns:
        Loss encouraging smooth acceleration
    """
    B, T, _ = trajectory.shape
    
    if T < 2:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Velocity
    velocity = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
    
    # Acceleration (rate of change of velocity)
    acceleration = torch.diff(velocity, dim=1)  # (B, T-2, 3)
    
    # Smoothness: penalize large changes in acceleration (jerk)
    jerk = torch.diff(acceleration, dim=1)  # (B, T-3, 3)
    
    # Apply mask
    smoothness_loss = torch.mean(torch.norm(jerk, dim=-1) * mask[:, 3:].float())
    
    return smoothness_loss


def energy_conservation_loss(trajectory: torch.Tensor, times: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Approximate energy conservation loss
    Penalize unexplained changes in kinetic + potential energy
    
    Args:
        trajectory: (B, T, 3) - 3D positions
        times: (B, T) - timestamps
        mask: (B, T) - visibility mask
    
    Returns:
        Loss enforcing approximate energy conservation
    """
    B, T, _ = trajectory.shape
    
    if T < 2:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Velocity
    positions = trajectory[mask.bool()]
    time_points = times[mask.bool()]
    
    if len(positions) < 2:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Approximate velocity from position changes
    dpos = torch.diff(positions, dim=0)  # (valid_count-1, 3)
    dtime = torch.diff(time_points)  # (valid_count-1,)
    
    velocity_norm = torch.norm(dpos, dim=-1) / dtime  # Speed
    
    # Kinetic energy proportional to v²
    kinetic = velocity_norm ** 2
    
    # Potential energy proportional to z
    potential = positions[:-1, 2]
    
    # Total energy should decrease slowly (due to air resistance)
    # but not dramatically change frame-to-frame
    total_energy = kinetic + potential
    
    # Penalize sudden energy changes (except expected air resistance decay)
    energy_diff = torch.abs(torch.diff(total_energy))
    energy_loss = torch.mean(energy_diff)
    
    return energy_loss


def trajectory_continuity_loss(trajectory: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Enforce trajectory continuity - consecutive points shouldn't jump
    
    Args:
        trajectory: (B, T, 3) - 3D positions
        mask: (B, T) - visibility mask
    
    Returns:
        Loss enforcing smooth trajectory
    """
    B, T, _ = trajectory.shape
    
    if T < 2:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Displacement between consecutive frames
    displacement = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
    distance = torch.norm(displacement, dim=-1)  # (B, T-1)
    
    # Penalize unphysically large jumps (> 10 meters between frames)
    # For a ball traveling at ~30 m/s and sampling at 50 Hz, max ~0.6m per frame
    max_distance = 2.0  # meters
    continuity_loss = torch.relu(distance - max_distance).mean()
    
    return continuity_loss


def velocity_trajectory_consistency_loss(
    trajectory: torch.Tensor,
    pred_velocity: torch.Tensor,
    mask: torch.Tensor,
    dt: float = 0.02
) -> torch.Tensor:
    """
    Enforce consistency: predicted velocity should match trajectory derivatives
    
    Args:
        trajectory: (B, T, 3) - 3D positions
        pred_velocity: (B, 3) - predicted velocity
        mask: (B, T) - visibility mask
        dt: Time step between frames
    
    Returns:
        Loss enforcing velocity-trajectory consistency
    """
    B, T, _ = trajectory.shape
    
    if T < 2:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Compute actual velocity from trajectory differences
    pos_diff = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
    actual_velocity = torch.mean(pos_diff / dt, dim=1)  # (B, 3) - average velocity
    
    # Loss: difference between predicted and actual velocity
    velocity_consistency = torch.mean((pred_velocity - actual_velocity) ** 2)
    
    return velocity_consistency


def magnus_effect_loss(
    trajectory: torch.Tensor,
    pred_velocity: torch.Tensor,
    pred_spin: torch.Tensor,
    mask: torch.Tensor,
    dt: float = 0.02
) -> torch.Tensor:
    """
    Enforce Magnus effect constraint: spin creates lateral acceleration
    perpendicular to velocity direction
    
    The Magnus force is: F_magnus ∝ ω × v
    This creates lateral acceleration: a_lateral ∝ ω × v
    
    Args:
        trajectory: (B, T, 3) - observed 3D positions
        pred_velocity: (B, 3) - predicted velocity
        pred_spin: (B, 3) - predicted angular velocity (spin)
        mask: (B, T) - visibility mask
        dt: Time step between frames
    
    Returns:
        Loss enforcing Magnus effect constraint
    """
    B, T, _ = trajectory.shape
    
    if T < 3:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Compute actual acceleration from trajectory
    pos_diff1 = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
    pos_diff2 = torch.diff(pos_diff1, dim=1)  # (B, T-2, 3)
    actual_accel = pos_diff2 / (dt ** 2)  # (B, T-2, 3)
    
    # Compute gravity component (downward acceleration)
    gravity_accel = torch.zeros_like(actual_accel)
    gravity_accel[:, :, 2] = -GRAVITY  # z-component
    
    # Remove gravity to get non-gravity acceleration (due to Magnus + drag)
    lateral_accel = actual_accel - gravity_accel  # (B, T-2, 3)
    
    # Predicted Magnus acceleration: proportional to ω × v
    # F_magnus = S * (ω × v) where S is spin-dependent constant
    # For simple approximation: a_magnus ∝ ω × v
    
    # Compute cross product ω × v
    # ω: (B, 3) -> (B, 1, 3) for broadcasting
    # v: (B, 3) -> (B, 1, 3) for broadcasting
    omega = pred_spin.unsqueeze(1)  # (B, 1, 3)
    velocity = pred_velocity.unsqueeze(1)  # (B, 1, 3)
    
    # Cross product
    magnus_dir = torch.cross(omega, velocity, dim=-1)  # (B, 1, 3)
    
    # Normalize spin magnitude for magnitude scaling
    omega_magnitude = torch.norm(pred_spin, dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 1)
    velocity_magnitude = torch.norm(pred_velocity, dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 1)
    
    # Expected lateral acceleration magnitude proportional to |ω| * |v|
    expected_accel_magnitude = (omega_magnitude * velocity_magnitude) / 100.0  # Scale factor
    
    # Direction should match cross product
    if torch.norm(magnus_dir) > 1e-6:
        magnus_dir_normalized = magnus_dir / (torch.norm(magnus_dir, dim=-1, keepdim=True) + 1e-6)
    else:
        magnus_dir_normalized = torch.zeros_like(magnus_dir)
    
    predicted_lateral_accel = expected_accel_magnitude * magnus_dir_normalized  # (B, 1, 3)
    
    # Broadcast to match actual_accel shape
    predicted_lateral_accel = predicted_lateral_accel.expand_as(lateral_accel)
    
    # Loss: difference between predicted and actual lateral acceleration
    magnus_loss = torch.mean((lateral_accel - predicted_lateral_accel) ** 2)
    
    return magnus_loss


def trajectory_curvature_consistency_loss(
    trajectory: torch.Tensor,
    pred_spin: torch.Tensor,
    mask: torch.Tensor,
    dt: float = 0.02
) -> torch.Tensor:
    """
    Enforce consistency: spin should produce curvature in trajectory
    High spin → high curvature in direction perpendicular to motion
    
    Args:
        trajectory: (B, T, 3) - 3D positions
        pred_spin: (B, 3) - predicted spin
        mask: (B, T) - visibility mask
        dt: Time step between frames
    
    Returns:
        Loss enforcing spin-curvature relationship
    """
    B, T, _ = trajectory.shape
    
    if T < 3:
        return torch.tensor(0.0, device=trajectory.device)
    
    # Compute curvature from trajectory
    pos_diff = torch.diff(trajectory, dim=1)  # (B, T-1, 3)
    
    # Tangent vectors (velocity direction)
    tangent = pos_diff / (torch.norm(pos_diff, dim=-1, keepdim=True) + 1e-6)  # (B, T-1, 3)
    
    # Change in tangent direction = curvature indicator
    tangent_diff = torch.diff(tangent, dim=1)  # (B, T-2, 3)
    curvature = torch.norm(tangent_diff, dim=-1)  # (B, T-2)
    
    # Expected curvature proportional to spin magnitude
    spin_magnitude = torch.norm(pred_spin, dim=-1)  # (B,)
    
    # Scale spin magnitude to curvature range (spin in rad/s, curvature is unitless)
    # Use a scaling factor to relate them
    expected_curvature = (spin_magnitude / 100.0).unsqueeze(1)  # (B, 1)
    
    # Loss: curvature should be high when spin is high
    # Penalize: |actual_curvature - expected_curvature|
    curvature_loss = torch.mean((curvature - expected_curvature) ** 2)
    
    return curvature_loss


# ============================================================================
# PINN MODEL
# ============================================================================

class TrajectoryToSpinMLP(nn.Module):
    """
    MLP that maps trajectory window to velocity and spin estimates
    
    ⚠️  NOT a Physics-Informed Neural Network (PINN)
    This is SUPERVISED REGRESSION with physics-guided input
    
    Input: Trajectory of 3D ball positions (B, T, 3)
    Output: 3D velocity (B, 3) and 3D angular velocity/spin (B, 3)
    """
    
    def __init__(self, window_size: int = 5, hidden_dim: int = 256, num_layers: int = 4):
        super(TrajectoryToSpinMLP, self).__init__()
        
        self.window_size = window_size
        
        # Input: window of positions flattened [x1, y1, z1, x2, y2, z2, ..., xT, yT, zT]
        # IMPORTANT: forward() expects T == window_size (or will auto-crop to last window_size frames)
        input_dim = window_size * 3
        # Output: velocity (3) + spin (3)
        output_dim = 6
        
        layers = []
        prev_dim = input_dim
        
        for _ in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, trajectory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            trajectory: (B, T, 3) - 3D ball positions over time
                        NOTE: T must equal self.window_size, or will be sliced to last window_size frames
        
        Returns:
            velocity: (B, 3) - estimated linear velocity
            spin: (B, 3) - estimated angular velocity
        """
        B, T, _ = trajectory.shape
        
        # Auto-slice to window_size if needed (use last window_size frames)
        if T > self.window_size:
            trajectory = trajectory[:, -self.window_size:, :]  # (B, window_size, 3)
        elif T < self.window_size:
            raise ValueError(
                f"Trajectory too short: got T={T} frames, need at least {self.window_size}. "
                f"Cannot extrapolate beyond available data."
            )
        # If T == window_size, use as-is
        
        # Use a sliding window approach: take the last `window_size` positions
        # and estimate velocity and spin from the motion pattern
        window = trajectory[:, -self.window_size:, :]  # (B, window_size, 3)
        
        # Flatten the window
        flattened = window.reshape(B, -1)  # (B, window_size * 3)
        
        # Forward pass through network
        output = self.network(flattened)  # (B, 6)
        
        # Split output: [velocity(3) | spin(3)]
        velocity = output[:, :3]  # (B, 3)
        spin = output[:, 3:6]  # (B, 3)
        
        return velocity, spin


# ============================================================================
# HYBRID PINN TRAINER
# ============================================================================

class TrajectoryToSpinTrainer:
    """
    Trainer for trajectory-to-spin estimation MLP
    Supervised regression with optional physics-guided loss terms
    
    NOT a true PINN trainer (no physics-based loss, no ODE solver)
    """
    
    def __init__(self, model: TrajectoryToSpinMLP, device: str = 'cuda:0'):
        # Fallback to CPU if CUDA not available
        if 'cuda' in device and not torch.cuda.is_available():
            device = 'cpu'
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
    
    def train_step(
        self,
        trajectory: torch.Tensor,
        gt_velocity: torch.Tensor,
        gt_spin: torch.Tensor,
        mask: torch.Tensor,
        dt: float = 0.02,
        **loss_weights
    ) -> Dict[str, float]:
        """
        Single training step - SUPERVISED regression for velocity and spin
        
        ⚠️  IMPORTANT: This is NOT a true Physics-Informed Neural Network
        This is SUPERVISED REGRESSION: trajectory window → velocity + spin labels
        
        Semantic:
        - Model outputs a SINGLE velocity (B, 3) and spin (B, 3) for entire window
        - Over 5 frames (~0.1s), spin decay is ~1-2% → approximation is valid
        
        Loss composition:
        1. MSE on velocity (supervised)
        2. MSE on spin (supervised)
        3. Velocity consistency (physics guidance: pred_velocity should match trajectory derivative)
        
        To be a true PINN, we would need:
        - Forward simulate: velocity + spin → trajectory via physics ODE
        - Compare simulated vs observed trajectory
        (Currently: we only use trajectory to guide velocity estimation)
        
        Args:
            trajectory: (B, T, 3) - trajectory window positions
            gt_velocity: (B, 3) - ground truth linear velocity
            gt_spin: (B, 3) - ground truth angular velocity
            mask: (B, T) - visibility mask
            dt: Time step between frames
            **loss_weights: Loss weights
        
        Returns:
            Dictionary of loss values
        """
        self.optimizer.zero_grad()
        
        # Forward pass
        pred_velocity, pred_spin = self.model(trajectory)  # (B, 3), (B, 3)
        
        # ========================================
        # SUPERVISED LOSSES (learn from labels)
        # ========================================
        mse_velocity = torch.mean((pred_velocity - gt_velocity) ** 2)
        mse_spin = torch.mean((pred_spin - gt_spin) ** 2)
        
        # ========================================
        # PHYSICS GUIDANCE (optional)
        # ========================================
        # Velocity consistency: predicted velocity should match trajectory derivatives
        velocity_consistency = velocity_trajectory_consistency_loss(
            trajectory, pred_velocity, mask, dt=dt
        )
        
        # ========================================
        # TOTAL LOSS
        # ========================================
        total_loss = (
            mse_velocity +
            loss_weights.get('lambda_spin', 1.0) * mse_spin +
            loss_weights.get('lambda_velocity_consistency', 0.5) * velocity_consistency
        )
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return {
            'total': total_loss.item(),
            'mse_velocity': mse_velocity.item(),
            'mse_spin': mse_spin.item(),
            'velocity_consistency': velocity_consistency.item(),
        }
    
    def save_checkpoint(
        self,
        epoch: int,
        loss_history: List[float],
        model_name: str = 'pinn',
        save_dir: str = None
    ) -> str:
        """
        Save model checkpoint with metadata
        
        Args:
            epoch: Current epoch number
            loss_history: List of training losses
            model_name: Name for checkpoint directory
            save_dir: Override default save directory (defaults to weights_path/pinn)
        
        Returns:
            Path to saved checkpoint
        """
        if save_dir is None:
            save_dir = os.path.join(weights_path, model_name)
        
        # Create directory if it doesn't exist
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Prepare checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss_history': loss_history,
            'model_config': {
                'hidden_dim': 256,
                'num_layers': 4,
                'input_dim': 10,
                'output_dim': 3
            }
        }
        
        # Save checkpoint
        checkpoint_path = os.path.join(save_dir, f'pinn_epoch_{epoch:04d}.pt')
        torch.save(checkpoint, checkpoint_path)
        print(f"✓ Checkpoint saved: {checkpoint_path}")
        
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """
        Load model checkpoint and restore training state
        
        Args:
            checkpoint_path: Path to checkpoint file
        
        Returns:
            Dictionary with 'epoch' and 'loss_history'
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state if available
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"✓ Checkpoint loaded: {checkpoint_path}")
        print(f"  Resuming from epoch {checkpoint['epoch']}")
        
        return {
            'epoch': checkpoint['epoch'],
            'loss_history': checkpoint.get('loss_history', [])
        }
    
    def validate(
        self,
        initial_states: torch.Tensor,
        times: torch.Tensor,
        gt_trajectory: torch.Tensor,
        gt_spin: torch.Tensor,
        mask: torch.Tensor
    ) -> Dict[str, float]:
        """
        Validation without gradient computation
        """
        self.model.eval()
        
        with torch.no_grad():
            pred_trajectory, pred_spin = self.model(initial_states, times)
            
            # Position loss
            mse_pos = torch.mean(
                ((pred_trajectory - gt_trajectory) ** 2) * mask.unsqueeze(-1)
            )
            
            # Spin loss
            mse_spin = torch.mean(
                ((pred_spin - gt_spin) ** 2) * mask.unsqueeze(-1)
            )
            
            # Physics losses
            gravity_l = gravity_loss(pred_trajectory, times, mask)
            smoothness_l = velocity_smoothness_loss(pred_trajectory, mask)
            energy_l = energy_conservation_loss(pred_trajectory, times, mask)
            continuity_l = trajectory_continuity_loss(pred_trajectory, mask)
        
        self.model.train()
        
        return {
            'mse_pos': mse_pos.item(),
            'mse_spin': mse_spin.item(),
            'gravity': gravity_l.item(),
            'smoothness': smoothness_l.item(),
            'energy': energy_l.item(),
            'continuity': continuity_l.item()
        }


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def extract_initial_state(positions: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """
    Extract initial state from trajectory
    
    Returns: (B, 9) - [x0, y0, z0, vx0, vy0, vz0, ωx0, ωy0, ωz0]
    """
    # Position at t=0
    r0 = positions[:, 0, :]  # (B, 3)
    
    # Velocity approximation from first two frames
    dr = positions[:, 1, :] - positions[:, 0, :]  # (B, 3)
    dt = times[:, 1] - times[:, 0]  # (B,)
    v0 = dr / dt.unsqueeze(-1)  # (B, 3)
    
    # Angular velocity (spin) - not directly available from position
    # Can be initialized to zero or from training data
    omega0 = torch.zeros_like(r0)  # (B, 3)
    
    initial_state = torch.cat([r0, v0, omega0], dim=-1)  # (B, 9)
    
    return initial_state


def extract_spin_targets(batch) -> torch.Tensor:
    """
    Extract spin (angular velocity) from batch data
    
    TableTennisDataset returns rotation as (B, 3) - [ωx, ωy, ωz]
    We replicate this across all timesteps: (B, T, 3)
    
    Args:
        batch: From TableTennisDataset - returns (r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext)
    
    Returns:
        spin: (B, T, 3) - spin replicated for all timesteps
    """
    rotation = batch[4]  # (B, 3) - [ωx, ωy, ωz]
    T = batch[5].shape[1]  # Get T from times shape (B, T)
    
    # Replicate spin for all timesteps (assume constant spin during flight)
    spin = rotation.unsqueeze(1).expand(-1, T, -1)  # (B, T, 3)
    
    return spin


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    """
    Compute evaluation metrics
    """
    # Position error
    pos_error = torch.sqrt(torch.sum((pred - gt) ** 2, dim=-1))  # (B, T)
    
    # Masked metrics
    valid_error = pos_error[mask.bool()]
    
    return {
        'mean_error': valid_error.mean().item(),
        'std_error': valid_error.std().item(),
        'max_error': valid_error.max().item(),
    }


if __name__ == '__main__':
    # Example usage
    print("Creating PINN model...")
    model = PhysicsInformedMLP(hidden_dim=256, num_layers=4)
    trainer = HybridPINNTrainer(model, device='cuda:0')
    
    print("Model created successfully!")
    print(f"Parameter count: {sum(p.numel() for p in model.parameters()):,}")
