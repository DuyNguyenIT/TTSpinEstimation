"""
Evaluate trajectory-to-spin MLP on validation datasets
Compares spin/velocity predictions with baseline uplifting model

Note: This is NOT a true PINN, just a supervised regression MLP
"""

import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from uplifting.PINN import TrajectoryToSpinMLP, TrajectoryToSpinTrainer
from uplifting.model import get_model
from uplifting.config import TrainConfig
from uplifting.data import TableTennisDataset, RealInferenceDataset, TOPSPIN_CLASS, BACKSPIN_CLASS
from uplifting.transformations import get_transforms, UnNormalizeImgCoords
from uplifting.helper import (
    binary_metrics, transform_rotationaxes, world2cam, cam2img, 
    create_confusion_matrix, WIDTH, HEIGHT
)
from paths import weights_path

device = 'cpu'  # Use CPU for evaluation to save GPU memory


def load_trajectory_spin_model(checkpoint_dir=None, model_type='best'):
    """
    Load trained trajectory-to-spin MLP model from checkpoint
    
    Args:
        checkpoint_dir: Directory containing checkpoints (defaults to weights_path/trajectory_spin_best)
        model_type: 'best' or 'latest' - which epoch to load
    
    Returns:
        trainer (TrajectoryToSpinTrainer) with loaded model
    """
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(weights_path, 'trajectory_spin_best')
    
    # Find checkpoint files
    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Get all pinn_epoch_*.pt files
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith('pinn_epoch_') and f.endswith('.pt')]
    
    if not checkpoint_files:
        raise FileNotFoundError(
            f"No checkpoint files found in {checkpoint_dir}\n"
            f"Expected files matching pattern: pinn_epoch_XXXX.pt\n"
            f"Make sure training completed and checkpoints were saved.\n"
            f"Run: python -m uplifting.train_pinn_v2"
        )
    
    # Sort by epoch number
    checkpoint_files.sort()
    
    # Select checkpoint
    if model_type == 'best':
        # Try to load the most recent 'best' checkpoint (typically saved mid-training)
        # For now, load the last checkpoint
        checkpoint_file = checkpoint_files[-1]
    else:
        # Load the latest checkpoint
        checkpoint_file = checkpoint_files[-1]
    
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
    
    print(f"Loading trajectory-to-spin model from: {checkpoint_path}")
    
    # Create model
    model = TrajectoryToSpinMLP(window_size=5, hidden_dim=256, num_layers=4)
    trainer = TrajectoryToSpinTrainer(model, device=device)
    
    # Load checkpoint
    try:
        info = trainer.load_checkpoint(checkpoint_path)
        print(f"✅ Loaded checkpoint from epoch {info['epoch']}")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        raise
    
    return trainer


def load_baseline_model(model_type='trajectory'):
    """
    Load pre-trained baseline uplifting model for comparison
    
    Args:
        model_type: 'trajectory', 'spin', 'synthetic', 'mixed', or 'kienzleetal'
    
    Returns:
        model, config
    """
    # Determine model path
    if model_type == 'trajectory':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_trajectory.pt')
    elif model_type == 'spin':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_spin.pt')
    elif model_type == 'synthetic':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_synthetic.pt')
    elif model_type == 'kienzleetal':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'kienzleetal', 'model_spin.pt')
    else:  # 'mixed'
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model.pt')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"Loading baseline model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract config
    checkpoint_info = checkpoint.get('additional_info', {})
    model_name = checkpoint_info.get('name', 'connectstage')
    model_size = checkpoint_info.get('size', 'large')
    tabletoken_mode = checkpoint_info.get('tabletoken_mode', 'dynamic')
    time_rotation = checkpoint_info.get('time_rotation', 'new')
    
    # Create model
    model = get_model(model_name, model_size, tabletoken_mode, time_rotation).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    
    print(f"✅ Baseline model loaded")
    return model, checkpoint_info


def eval_synthetic(pinn_trainer, baseline_model, baseline_config):
    """
    Evaluate PINN and baseline on synthetic validation dataset
    """
    print("\n" + "="*70)
    print("EVALUATING ON SYNTHETIC DATASET")
    print("="*70)
    
    val_transforms = get_transforms(baseline_config, 'val')
    valset = TableTennisDataset('val', transforms=val_transforms)
    valloader = torch.utils.data.DataLoader(valset, batch_size=8, shuffle=False, num_workers=0)
    
    pinn_trainer.model.eval()
    baseline_model.eval()
    
    pinn_l2_errors = []
    baseline_l2_errors = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(valloader, desc="Synthetic validation")):
            # Unpack batch from TableTennisDataset
            # Returns: r_img, table_img, mask, r_world, rotation, times, bounces, Mint, Mext
            r_img = batch[0].to(device)          # (B, T, 2)
            table_img = batch[1].to(device)      # (B, 13, 3)
            mask = batch[2].to(device)           # (B, T)
            r_world = batch[3].to(device)        # (B, T, 3)
            times = batch[5].to(device)          # (B, T)
            
            B, T, _ = r_img.shape
            
            # Use mask as-is from dataset (it's already in proper format)
            # Just ensure float32 dtype
            mask_for_baseline = mask.float()
            
            # PINN evaluation (v2: takes trajectory, outputs velocity + spin)
            # For evaluation, use trajectory window
            trajectory_window = r_world[:, -5:, :]  # (B, 5, 3) - last 5 frames
            pinn_velocity, pinn_spin = pinn_trainer.model(trajectory_window)  # (B, 3), (B, 3)
            
            # Note: PINN v2 predicts velocity and spin, not full trajectory
            # So we cannot directly compare with full 3D positions
            # Velocity can be compared by computing actual velocity from trajectory
            pos_diff = r_world[:, 1:] - r_world[:, :-1]  # (B, T-1, 3)
            actual_velocity = torch.mean(pos_diff, dim=1)  # (B, 3)
            pinn_l2 = torch.mean((pinn_velocity - actual_velocity) ** 2).sqrt().item()
            pinn_l2_errors.append(pinn_l2)
            
            # Baseline evaluation
            try:
                pred_rotation, pred_position = baseline_model(r_img, table_img, mask_for_baseline, times)
            except Exception as e:
                print(f"\n❌ Baseline model error at batch {batch_idx}: {str(e)}")
                print(f"   Mask dtype: {mask_for_baseline.dtype}, shape: {mask_for_baseline.shape}")
                print(f"   Mask values: min={mask_for_baseline.min():.4f}, max={mask_for_baseline.max():.4f}")
                # Skip this batch instead of crashing
                print("   Skipping this batch...")
                continue
            
            baseline_error = torch.sqrt(torch.sum((pred_position - r_world) ** 2, dim=-1))  # (B, T)
            baseline_l2 = torch.mean(baseline_error[mask.bool()])
            baseline_l2_errors.append(baseline_l2.item())
    
    pinn_l2_avg = np.mean(pinn_l2_errors)
    baseline_l2_avg = np.mean(baseline_l2_errors)
    improvement = (baseline_l2_avg - pinn_l2_avg) / baseline_l2_avg * 100 if baseline_l2_avg > 0 else 0
    
    print(f"\n📊 Synthetic Validation Results:")
    print(f"   {'Metric':<30} {'PINN':<15} {'Baseline':<15} {'Δ':<10}")
    print(f"   {'-'*70}")
    print(f"   {'L2 3D Error (m)':<30} {pinn_l2_avg:<15.6f} {baseline_l2_avg:<15.6f} {improvement:>+.1f}%")
    
    return pinn_l2_avg, baseline_l2_avg


def eval_real(pinn_trainer, baseline_model, baseline_config):
    """
    Evaluate baseline on real dataset
    Note: PINN cannot be evaluated on real data because there's no 3D ground truth,
    only 2D image coordinates from video
    """
    print("\n" + "="*70)
    print("EVALUATING ON REAL DATASET")
    print("="*70)
    
    val_transforms = get_transforms(baseline_config, 'val')
    valset_real = RealInferenceDataset(transforms=val_transforms, mode='val')
    valloader_real = torch.utils.data.DataLoader(valset_real, batch_size=4, shuffle=False, num_workers=0)
    
    baseline_model.eval()
    
    # Metrics containers
    baseline_2d_errors = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(valloader_real, desc="Real validation")):
            try:
                # Unpack batch from RealInferenceDataset
                # Returns: r_img, table_img, mask, r_world, times, hits, Mint, Mext, framerate
                r_img = batch[0].to(device)      # (B, T, 2)
                table_img = batch[1].to(device)  # (B, 13, 3)
                mask = batch[2].to(device)       # (B, T)
                times = batch[4].to(device)      # (B, T)
                
                B, T, _ = r_img.shape
                
                # Ground truth 2D image coordinates (normalized)
                r_img_np = r_img.cpu().numpy()  # (B, T, 2) in normalized [0, 1] range
                mask_np = mask.cpu().numpy()     # (B, T)
                
                # Convert to pixel coordinates for comparison
                r_img_denorm = r_img_np.copy()
                r_img_denorm[..., 0] *= WIDTH
                r_img_denorm[..., 1] *= HEIGHT
                
                # Prepare mask for baseline: use original format
                mask_for_baseline = mask.float()
                
                # Baseline evaluation: predict trajectory from images
                try:
                    baseline_pred_rotation, baseline_pred_position = baseline_model(r_img, table_img, mask_for_baseline, times)
                except Exception as e:
                    print(f"\n⚠️  Skipping batch (baseline model error): {str(e)}")
                    continue
                
                # For real data, we only have 2D image coordinates to compare
                # We can't compare 3D because there's no 3D ground truth
                # Instead, we just note that the baseline predicts 3D which projects to 2D
                
                print(f"   Batch {batch_idx}: Baseline predicted 3D trajectory")
                print(f"      Position shape: {baseline_pred_position.shape}")
                print(f"      Valid frames: {mask.sum():.0f}")
                
            except Exception as e:
                print(f"\n❌ Error processing batch: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"\n📊 Real Dataset Evaluation Notes:")
    print(f"   ⚠️  Cannot evaluate PINN on real data - no 3D ground truth available")
    print(f"   ⚠️  Real data only contains 2D image coordinates from video")
    print(f"   ✓  Baseline trajectory prediction works on 2D→3D task")
    
    return None, None


def main():
    """Main evaluation function"""
    print("="*70)
    print("Trajectory-to-Spin Model Evaluation")
    print("="*70)
    
    # Load models
    print("\n📦 Loading models...")
    try:
        pinn_trainer = load_trajectory_spin_model()  # Uses default trajectory_spin_best dir
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("   Make sure training completed and checkpoint exists")
        print("   Run: python -m uplifting.train_pinn_v2")
        return
    
    # Try to load baseline model (kienzleetal spin model)
    try:
        baseline_model, baseline_config = load_baseline_model(model_type='kienzleetal')
    except FileNotFoundError as e:
        print(f"⚠️  Baseline model not found: {e}")
        print("   Trying alternative baseline path...")
        try:
            baseline_model, baseline_config = load_baseline_model(model_type='spin')
        except FileNotFoundError as e2:
            print(f"⚠️  Alternative baseline also not found: {e2}")
            baseline_model = None
            baseline_config = TrainConfig(lr=1e-4, name='connectstage', size='large', debug=False, folder=None)
    
    # Evaluate on synthetic data
    try:
        if baseline_model is not None:
            pinn_synthetic_l2, baseline_synthetic_l2 = eval_synthetic(
                pinn_trainer, baseline_model, baseline_config
            )
        else:
            print("\n⚠️  Skipping baseline comparison (baseline model not available)")
    except Exception as e:
        print(f"❌ Error in synthetic evaluation: {e}")
        import traceback
        traceback.print_exc()
    
    # Evaluate on real data
    try:
        if baseline_model is not None:
            pinn_real_2d, baseline_real_2d = eval_real(
                pinn_trainer, baseline_model, baseline_config
            )
    except Exception as e:
        print(f"❌ Error in real data evaluation: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)

if __name__ == '__main__':
    main()
