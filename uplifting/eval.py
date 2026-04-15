"""
Evaluate pre-trained uplifting model on validation datasets
"""
import os
import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from uplifting.model import get_model
from uplifting.config import TrainConfig
from uplifting.data import TableTennisDataset, RealInferenceDataset, TOPSPIN_CLASS, BACKSPIN_CLASS
from uplifting.transformations import get_transforms, UnNormalizeImgCoords
from uplifting.helper import (
    binary_metrics, transform_rotationaxes, world2cam, cam2img, 
    create_confusion_matrix, WIDTH, HEIGHT
)
from paths import weights_path

device = 'cuda:0'


def load_pretrained_model(model_type='trajectory', auto_detect=True):
    """
    Load pre-trained model from weights_path
    
    Args:
        model_type: 'trajectory', 'spin', 'synthetic', or 'mixed'
        auto_detect: Try different model names/sizes if loading fails
    
    Returns:
        model, config info from checkpoint
    """
    # Load checkpoint first to inspect it
    if model_type == 'trajectory':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_trajectory.pt')
    elif model_type == 'spin':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_spin.pt')
    elif model_type == 'synthetic':
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model_synthetic.pt')
    else:  # 'mixed' or 'model'
        model_path = os.path.join(weights_path, 'inference_uplifting', 'ours', 'model.pt')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Try to determine model config from checkpoint
    checkpoint_info = checkpoint.get('additional_info', {})
    model_name = checkpoint_info.get('name', 'connectstage')
    model_size = checkpoint_info.get('size', 'large')
    tabletoken_mode = checkpoint_info.get('tabletoken_mode', 'dynamic')
    time_rotation = checkpoint_info.get('time_rotation', 'new')
    
    print(f"📋 Detected config from checkpoint:")
    print(f"   name: {model_name}")
    print(f"   size: {model_size}")
    print(f"   tabletoken_mode: {tabletoken_mode}")
    print(f"   time_rotation: {time_rotation}")
    
    # Create model
    model = get_model(model_name, model_size, tabletoken_mode, time_rotation).to(device)
    
    try:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print(f"✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        
        # Try alternative architectures if auto_detect is True
        if auto_detect:
            print("\n⚠️  Trying alternative model architectures...")
            alternatives = [
                ('singlestage', model_size, tabletoken_mode, time_rotation),
                ('multistage', model_size, tabletoken_mode, time_rotation),
                ('connectstage', 'base', tabletoken_mode, time_rotation),
                ('singlestage', 'base', tabletoken_mode, time_rotation),
            ]
            
            for alt_name, alt_size, alt_mode, alt_time in alternatives:
                try:
                    print(f"   Trying {alt_name}_{alt_size}...")
                    model = get_model(alt_name, alt_size, alt_mode, alt_time).to(device)
                    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                    print(f"   ✅ Successfully loaded with {alt_name}_{alt_size}")
                    return model, checkpoint_info
                except:
                    continue
        
        raise RuntimeError(f"Could not load model. Architecture mismatch with checkpoint.")
    
    model.eval()
    return model, checkpoint_info


def eval_synthetic(model, config):
    """Evaluate on synthetic validation dataset"""
    print("\n" + "="*60)
    print("EVALUATING ON SYNTHETIC DATASET")
    print("="*60)
    
    val_transforms = get_transforms(config, 'val')
    valset = TableTennisDataset('val', transforms=val_transforms)
    valloader = torch.utils.data.DataLoader(valset, batch_size=16, shuffle=False, num_workers=0)
    
    metric_fn = lambda x, y: torch.sum(torch.sqrt(torch.sum((x-y)**2, dim=1)))
    metricabs_fn = lambda x, y: torch.sum(torch.abs(torch.norm(x, dim=1) - torch.norm(y, dim=1)))
    metricangle_fn = lambda x, y: torch.sum(torch.rad2deg(torch.acos(
        torch.einsum('bi, bi -> b', x, y) / (torch.norm(x, dim=1) * torch.norm(y, dim=1))
    )))
    
    model.eval()
    metric_total = 0
    metricabs_total = 0
    metricangle_total = 0
    num_batches = 0
    
    with torch.no_grad():
        for data in tqdm(valloader, desc="Synthetic validation"):
            r_img, table_img, mask, r_world, rotation, times, hits, _, _ = data
            r_img = r_img.to(device)
            table_img = table_img.to(device)
            mask = mask.to(device)
            times = times.to(device)
            
            pred_rotation, pred_position = model(r_img, table_img, mask, times)
            
            # Transform to ball coordinate system
            rotation = transform_rotationaxes(rotation.to(device), r_world.to(device))
            if config.transform_mode == 'global':
                pred_rotation = transform_rotationaxes(pred_rotation, r_world.to(device))
            
            metric_total += metric_fn(pred_rotation, rotation).item()
            metricabs_total += metricabs_fn(pred_rotation, rotation).item()
            metricangle_total += metricangle_fn(pred_rotation, rotation).item()
            num_batches += 1
    
    metric_avg = metric_total / num_batches
    metricabs_avg = metricabs_total / num_batches
    metricangle_avg = metricangle_total / num_batches
    
    print(f"\n📊 Synthetic Validation Results:")
    print(f"   L2 Rotation Error: {metric_avg:.4f}")
    print(f"   Magnitude Error: {metricabs_avg:.4f}")
    print(f"   Angle Error (deg): {metricangle_avg:.4f}")
    
    return metric_avg


def eval_real(model, config):
    """Evaluate on real data validation dataset"""
    print("\n" + "="*60)
    print("EVALUATING ON REAL DATASET")
    print("="*60)
    
    val_transforms = get_transforms(config, 'val')
    valset_real = RealInferenceDataset(transforms=val_transforms, mode='val')
    valloader_real = torch.utils.data.DataLoader(valset_real, batch_size=4, shuffle=False, num_workers=0)
    
    denorm = UnNormalizeImgCoords()
    model.eval()
    
    metric_2D = 0
    TP, TN, FP, FN = 0, 0, 0, 0
    scores = []
    labels = []
    num_batches = 0
    
    with torch.no_grad():
        for data in tqdm(valloader_real, desc="Real validation"):
            r_img, table_img, mask, times, hits, Mint, Mext, spin_class = data
            r_img = r_img.to(device)
            table_img = table_img.to(device)
            mask = mask.to(device)
            times = times.to(device)
            
            pred_rotation, pred_position = model(r_img, table_img, mask, times)
            
            # Transform if needed
            if config.transform_mode == 'global':
                pred_rotation = transform_rotationaxes(pred_rotation, pred_position)
            
            # Denormalize coordinates
            data_gt = denorm({'r_img': r_img.cpu().numpy(), 'table_img': table_img.cpu().numpy()})
            r_img_denorm = data_gt['r_img']
            
            # Calculate 2D projection error
            pred_pos_2D = cam2img(world2cam(pred_position, Mext.to(device)), Mint.to(device))
            pred_pos_2D_np = pred_pos_2D.cpu().numpy()
            
            # 2D distance error
            B, T, _ = pred_pos_2D_np.shape
            for b in range(B):
                for t in range(T):
                    if mask[b, t] == 0:
                        pred_pos_2D_np[b, t] = np.array([0, 0])
                        r_img_denorm[b, t] = np.array([0, 0])
            
            dist_errors = np.sum(np.sqrt(np.sum((pred_pos_2D_np - r_img_denorm) ** 2, axis=-1)) * 
                               mask.cpu().numpy(), axis=1) / np.sum(mask.cpu().numpy(), axis=1)
            metric_2D += np.sum(dist_errors)
            
            # Binary spin metrics
            for b in range(B):
                if spin_class[b] == TOPSPIN_CLASS:
                    if pred_rotation[b, 1] > 0:
                        TP += 1
                    else:
                        FN += 1
                elif spin_class[b] == BACKSPIN_CLASS:
                    if pred_rotation[b, 1] < 0:
                        TN += 1
                    else:
                        FP += 1
                
                if spin_class[b] in [BACKSPIN_CLASS, TOPSPIN_CLASS]:
                    scores.append(pred_rotation[b, 1].item())
                    labels.append(1 if spin_class[b] == TOPSPIN_CLASS else 0)
            
            num_batches += 1
    
    metric_2D /= num_batches
    normed_metric_2D = metric_2D / (WIDTH ** 2 + HEIGHT ** 2) ** 0.5
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    f1_plus = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) > 0 else 0
    f1_minus = 2 * TN / (2 * TN + FN + FP) if (2 * TN + FN + FP) > 0 else 0
    macro_f1 = (f1_plus + f1_minus) / 2
    roc_auc = roc_auc_score(labels, scores) if len(set(labels)) > 1 else 0
    
    print(f"\n📊 Real Dataset Validation Results:")
    print(f"   2D Projection Error: {metric_2D:.4f} pixels")
    print(f"   Normalized 2D Error: {normed_metric_2D:.4f}")
    print(f"   Spin Accuracy: {accuracy:.4f}")
    print(f"   F1 Score (Macro): {macro_f1:.4f}")
    print(f"   ROC-AUC: {roc_auc:.4f}")
    print(f"   TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}")
    
    return normed_metric_2D, macro_f1, roc_auc


def main():
    # Load model
    model, checkpoint_info = load_pretrained_model(model_type='trajectory')
    
    print(f"\n📋 Checkpoint Info:")
    for key, value in checkpoint_info.items():
        print(f"   {key}: {value}")
    
    # Create config (must match training)
    config = TrainConfig(
        lr=1e-4,
        name='connectstage',
        size='large',
        debug=False,
        folder=None,
        exp_id=None
    )
    
    # Evaluate on both datasets
    metric_synthetic = eval_synthetic(model, config)
    metric_2d, metric_spin, metric_auc = eval_real(model, config)
    
    # Summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Synthetic L2 Error: {metric_synthetic:.4f}")
    print(f"Real 2D Error: {metric_2d:.4f}")
    print(f"Spin F1: {metric_spin:.4f}")
    print(f"ROC-AUC: {metric_auc:.4f}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
