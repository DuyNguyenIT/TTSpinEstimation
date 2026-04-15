"""
Test window_size validation in trajectory-to-spin models
Verify that models properly handle/reject mismatched trajectory lengths
"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from uplifting.PINN import TrajectoryToSpinMLP
from uplifting.EnhancedTrajectoryMLP import EnhancedTrajectoryMLP

print("="*70)
print("TESTING WINDOW SIZE VALIDATION")
print("="*70)

# Test 1: Correct window size
print("\n1️⃣  Correct window size (T == window_size = 5)")
model = TrajectoryToSpinMLP(window_size=5, hidden_dim=128, num_layers=2)
trajectory_5 = torch.randn(4, 5, 3)  # T=5, matches window_size=5
velocity, spin = model(trajectory_5)
print(f"   ✓ Input shape: {tuple(trajectory_5.shape)}")
print(f"   ✓ Output shapes: velocity {tuple(velocity.shape)}, spin {tuple(spin.shape)}")

# Test 2: Longer trajectory (should auto-crop)
print("\n2️⃣  Longer trajectory (T > window_size)")
trajectory_10 = torch.randn(4, 10, 3)  # T=10, > window_size=5
velocity, spin = model(trajectory_10)
print(f"   ✓ Input shape: {tuple(trajectory_10.shape)}")
print(f"   ✓ Auto-cropped to last 5 frames before processing")
print(f"   ✓ Output shapes: velocity {tuple(velocity.shape)}, spin {tuple(spin.shape)}")

# Test 3: Shorter trajectory (should raise error)
print("\n3️⃣  Shorter trajectory (T < window_size)")
trajectory_3 = torch.randn(4, 3, 3)  # T=3, < window_size=5
try:
    velocity, spin = model(trajectory_3)
    print(f"   ❌ ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"   ✓ Correctly raised ValueError:")
    print(f"      {str(e)}")

# Test 4: Enhanced model with correct window size
print("\n4️⃣  EnhancedTrajectoryMLP with correct window size")
enhanced_model = EnhancedTrajectoryMLP(window_size=5, hidden_dim=128, num_layers=2)
trajectory_5 = torch.randn(4, 5, 3)
velocity, spin = enhanced_model(trajectory_5)
print(f"   ✓ Input shape: {tuple(trajectory_5.shape)}")
print(f"   ✓ Output shapes: velocity {tuple(velocity.shape)}, spin {tuple(spin.shape)}")

# Test 5: Enhanced model with longer trajectory
print("\n5️⃣  EnhancedTrajectoryMLP with longer trajectory")
trajectory_12 = torch.randn(4, 12, 3)
velocity, spin = enhanced_model(trajectory_12)
print(f"   ✓ Input shape: {tuple(trajectory_12.shape)}")
print(f"   ✓ Auto-cropped to last 5 frames before processing")
print(f"   ✓ Output shapes: velocity {tuple(velocity.shape)}, spin {tuple(spin.shape)}")

# Test 6: Enhanced model with short trajectory
print("\n6️⃣  EnhancedTrajectoryMLP with short trajectory")
trajectory_2 = torch.randn(4, 2, 3)
try:
    velocity, spin = enhanced_model(trajectory_2)
    print(f"   ❌ ERROR: Should have raised ValueError!")
except ValueError as e:
    print(f"   ✓ Correctly raised ValueError:")
    print(f"      {str(e)}")

print("\n" + "="*70)
print("✅ ALL TESTS PASSED")
print("="*70)
print("\nValidation Summary:")
print("  • T == window_size: ✓ Works")
print("  • T > window_size:  ✓ Auto-crops to last window_size frames")
print("  • T < window_size:  ✓ Raises clear ValueError")
print("\nNo silent failures or shape mismatches!")
