"""
Evaluation script for Temporal Convolutional Network (TCN)
Compares TCN with PINN and baseline model on validation datasets
"""

import os
import torch
import numpy as np
from tqdm import tqdm

from uplifting.TCN import TemporalConvolutionalNetwork, extract_initial_state
from uplifting.PINN import TrajectoryToSpinMLP, TrajectoryToSpinTrainer
from uplifting.model import get_model
from uplifting.config import TrainConfig, EvalConfig
from uplifting.data import TableTennisDataset
from uplifting.transformations import get_transforms
from uplifting.helper import WIDTH, HEIGHT
from paths import weights_path

device = 'cpu'  # Use CPU for evaluation


def load_tcn_checkpoint(checkpoint_name='tcn_best.pt'):
    """Load trained TCN model from checkpoint"""
    checkpoint_dir = os.path.join(weights_path, 'tcn')
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading TCN checkpoint from: {checkpoint_path}")
    
    # Create model
    model = TemporalConvolutionalNetwork(
        input_dim=10,
        hidden_dim=128,
        num_layers=4,
        dropout=0.2
    )
    model.to(device)
    model.eval()
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"✅ TCN model loaded from epoch {checkpoint.get('epoch', '?')}")
    return model


def load_pinn_checkpoint(checkpoint_name='trajectory_spin_best.pt'):
    """Load trained Trajectory-to-Spin MLP model from checkpoint"""
    checkpoint_dir = os.path.join(weights_path, 'trajectory_spin')
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading Trajectory-to-Spin MLP checkpoint from: {checkpoint_path}")
    
    model = TrajectoryToSpinMLP(window_size=5, hidden_dim=256, num_layers=4)
    trainer = TrajectoryToSpinTrainer(model, device=device)
    info = trainer.load_checkpoint(checkpoint_path)
    
    return trainer


def load_baseline_model(model_type='ours'):
    """Load pre-trained baseline model
    
    Args:
        model_type: 'ours' or 'kienzleetal'
    """
    if model_type == 'kienzleetal':
        model_path = os.path.join(weights_path, 'kienzleetal', 'model_spin.pt')
    else:  # 'ours'
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_trajectory.pt')
    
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
    
    print(f"✅ Baseline model ({model_type}) loaded")
    return model, checkpoint_info


def evaluate_synthetic():
    """Evaluate all models on synthetic validation dataset"""
    print("\n" + "="*70)
    print("EVALUATING ON SYNTHETIC DATASET")
    print("="*70)
    
    # Load models
    print("\n📦 Loading models...")
    try:
        tcn_model = load_tcn_checkpoint(checkpoint_name='tcn_best.pt')
    except FileNotFoundError as e:
        print(f"❌ TCN not found: {e}")
        return None
    
    try:
        pinn_trainer = load_pinn_checkpoint(checkpoint_name='pinn_best.pt')
    except FileNotFoundError as e:
        print(f"⚠️  PINN not found: {e}")
        pinn_trainer = None
    
    # Load baseline models
    baseline_ours = None
    baseline_kienzleetal = None
    try:
        baseline_ours, baseline_config = load_baseline_model(model_type='ours')
    except FileNotFoundError as e:
        print(f"⚠️  Baseline (ours) not found: {e}")
    
    try:
        baseline_kienzleetal, baseline_config = load_baseline_model(model_type='kienzleetal')
    except FileNotFoundError as e:
        print(f"⚠️  Baseline (kienzleetal) not found: {e}")
    
    # Prepare dataset
    print("\n🔄 Preparing dataset...")
    config = TrainConfig(lr=1e-4, name='connectstage', size='large', debug=False, folder=None)
    val_transforms = get_transforms(config, 'val')
    valset = TableTennisDataset('val', transforms=val_transforms)
    valloader = torch.utils.data.DataLoader(valset, batch_size=8, shuffle=False, num_workers=0)
    print(f"✓ Validation set: {len(valset)} samples")
    
    # Evaluation
    tcn_errors = []
    pinn_errors = [] if pinn_trainer else None
    baseline_ours_errors = [] if baseline_ours else None
    baseline_kienzleetal_errors = [] if baseline_kienzleetal else None
    baseline_skipped = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(valloader, desc="Evaluating")):
            r_img = batch[0].to(device)
            table_img = batch[1].to(device)
            mask = batch[2].to(device)
            r_world = batch[3].to(device)
            times = batch[5].to(device)
            
            B, T, _ = r_img.shape
            
            # TCN evaluation
            initial_states = extract_initial_state(r_world, times)
            tcn_pred = tcn_model(initial_states, times)  # (B, T, 3)
            tcn_error = torch.sqrt(torch.sum((tcn_pred - r_world) ** 2, dim=-1))  # (B, T)
            mask_bool = mask.bool()
            tcn_l2 = torch.mean(tcn_error[mask_bool])
            tcn_errors.append(tcn_l2.item())
            
            # PINN evaluation
            if pinn_trainer:
                pinn_pred = pinn_trainer.model(initial_states, times)
                pinn_error = torch.sqrt(torch.sum((pinn_pred - r_world) ** 2, dim=-1))
                pinn_l2 = torch.mean(pinn_error[mask_bool])
                pinn_errors.append(pinn_l2.item())
            
            # Baseline (ours) evaluation
            if baseline_ours:
                try:
                    mask_for_baseline = mask.float()
                    pred_rotation, pred_position = baseline_ours(r_img, table_img, mask_for_baseline, times)
                    baseline_error = torch.sqrt(torch.sum((pred_position - r_world) ** 2, dim=-1))
                    baseline_l2 = torch.mean(baseline_error[mask_bool])
                    baseline_ours_errors.append(baseline_l2.item())
                except Exception as e:
                    baseline_skipped += 1
            
            # Baseline (kienzleetal) evaluation
            if baseline_kienzleetal:
                try:
                    mask_for_baseline = mask.float()
                    pred_rotation, pred_position = baseline_kienzleetal(r_img, table_img, mask_for_baseline, times)
                    baseline_error = torch.sqrt(torch.sum((pred_position - r_world) ** 2, dim=-1))
                    baseline_l2 = torch.mean(baseline_error[mask_bool])
                    baseline_kienzleetal_errors.append(baseline_l2.item())
                except Exception as e:
                    baseline_skipped += 1
    
    # Print results
    print("\n📊 SYNTHETIC VALIDATION RESULTS")
    print("="*70)
    
    tcn_avg = np.mean(tcn_errors)
    print(f"\nTCN (Temporal Convolutional Network)")
    print(f"  L2 3D Error: {tcn_avg:.6f} m")
    print(f"  Evaluated on {len(tcn_errors)} batches")
    
    if pinn_errors:
        pinn_avg = np.mean(pinn_errors)
        improvement = (pinn_avg - tcn_avg) / pinn_avg * 100
        print(f"\nPINN (Physics-Informed Neural Network)")
        print(f"  L2 3D Error: {pinn_avg:.6f} m")
        print(f"  TCN vs PINN: {improvement:+.1f}% {'better' if improvement > 0 else 'worse'}")
    
    if baseline_ours_errors:
        baseline_ours_avg = np.mean(baseline_ours_errors)
        improvement = (baseline_ours_avg - tcn_avg) / baseline_ours_avg * 100
        print(f"\nBaseline (Ours - model_trajectory.pt)")
        print(f"  L2 3D Error: {baseline_ours_avg:.6f} m")
        print(f"  TCN vs Baseline (Ours): {improvement:+.1f}% {'better' if improvement > 0 else 'worse'}")
    
    if baseline_kienzleetal_errors:
        baseline_kienzleetal_avg = np.mean(baseline_kienzleetal_errors)
        improvement = (baseline_kienzleetal_avg - tcn_avg) / baseline_kienzleetal_avg * 100
        print(f"\nBaseline (Kienzle et al. - model_spin.pt)")
        print(f"  L2 3D Error: {baseline_kienzleetal_avg:.6f} m")
        print(f"  TCN vs Baseline (Kienzle): {improvement:+.1f}% {'better' if improvement > 0 else 'worse'}")
        if baseline_skipped > 0:
            print(f"  ⚠️  Skipped {baseline_skipped} batches (mask validation)")
    
    print("="*70)
    
    return {
        'tcn': tcn_avg,
        'pinn': np.mean(pinn_errors) if pinn_errors else None,
        'baseline_ours': np.mean(baseline_ours_errors) if baseline_ours_errors else None,
        'baseline_kienzleetal': np.mean(baseline_kienzleetal_errors) if baseline_kienzleetal_errors else None,
    }


if __name__ == '__main__':
    print("="*70)
    print("TCN MODEL EVALUATION")
    print("="*70)
    
    results = evaluate_synthetic()
    
    if results:
        print("\n✅ Evaluation complete!")
        print("\nModel Comparison (3D L2 Error in meters):")
        print(f"  TCN:      {results['tcn']:.6f} m" + (" ← best" if results['tcn'] == min(v for v in results.values() if v) else ""))
        if results['pinn']:
            print(f"  PINN:     {results['pinn']:.6f} m" + (" ← best" if results['pinn'] == min(v for v in results.values() if v) else ""))
        if results['baseline']:
            print(f"  Baseline: {results['baseline']:.6f} m" + (" ← best" if results['baseline'] == min(v for v in results.values() if v) else ""))
