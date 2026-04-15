# SegFormer++ Quick Reference Guide

## Model Instantiation & Usage

### Table Detection

```python
from tabledetection.models.segformer_pp import Segformer_pp
import torch

# Create model
model = Segformer_pp(model_size='b2', pretraining=False)
model = model.to('cuda')
model.eval()

# Input: Single RGB image
batch_size = 2
image = torch.randn(batch_size, 3, 1600, 896)  # (B, C, H, W)

# Forward pass
output = model(image)
print(f"Output shape: {output.shape}")
# Output: torch.Size([2, 13, 400, 224])  [batch, channels=13, H/4, W/4]

# The 13 channels represent:
# - 8 channels: 4 table corners × (x, y coordinates)
# - 5 extra channels: for additional table information
```

### Ball Detection

```python
from balldetection.models.segformer_pp import Segformer_pp
import torch

# Create model
model = Segformer_pp(
    in_frames=3,              # 3 consecutive frames
    model_size='b2',
    pretraining=False,
    classify_invisible=True   # Enable visibility classification
)
model = model.to('cuda')
model.eval()

# Input: 3 consecutive frames stacked as channels
batch_size = 2
in_frames = 3
image = torch.randn(batch_size, 3*in_frames, 1600, 896)  # (B, C=9, H, W)

# Forward pass
seg_output, cls_output = model(image)

print(f"Segmentation output shape: {seg_output.shape}")
# Output: torch.Size([2, 1, 400, 224])  [batch, channels=1, H/4, W/4]
# This is the ball position heatmap (1 channel = single keypoint)

print(f"Classification output shape: {cls_output.shape}") if cls_output is not None else None
# Output: torch.Size([2, 2])  [batch, classes=2]
# 2 classes: [invisible=0, visible=1]
```

## Training Example

### Basic Training Loop

```python
import torch
from torch import nn, optim
from tabledetection.transforms import get_transform
from tabledetection.dataset import TTHQ

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Segformer_pp(model_size='b2', pretraining=False).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# Load data
transform = get_transform('train', (1600, 896))
dataset = TTHQ(mode='train', heatmap_sigma=6.0, transform=transform)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

# Training step
model.train()
for image, heatmap, table_coords in dataloader:
    image = image.to(device)
    heatmap = heatmap.to(device)
    
    # Forward pass
    pred = model(image)
    
    # Interpolate to match heatmap size
    B, _, heat_H, heat_W = heatmap.shape
    pred = torch.nn.functional.interpolate(pred, size=(heat_H, heat_W), mode='bilinear')
    
    # Loss and backprop
    loss = loss_fn(pred, heatmap)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## Model Configuration Reference

### Image Resolutions by Model Size

```python
# From config files:
RESOLUTION_MAPPING = {
    'segformerpp_b0': (1920, 1088),    # Largest: Mobile/real-time
    'segformerpp_b1': (1600, 896),
    'segformerpp_b2': (1600, 896),     # Sweet spot: balanced
    'segformerpp_b3': (1280, 704),
    'segformer_b4':  (1280, 704),
    'segformer_b5':  (1280, 704),      # Smallest: Maximum accuracy
}

# Note: Output is always 1/4 of input resolution
# Example: 1600×896 input → 400×224 output
```

### Training Hyperparameters (Default)

```python
BATCH_SIZE = 4
NUM_EPOCHS = 700  # Table detection
NUM_EPOCHS = 50   # Ball detection (TTHQ/TableTennis)
NUM_EPOCHS = 10   # Ball detection (BlurBall)
LEARNING_RATE = 1e-3
HEATMAP_SIGMA = 6.0  # Gaussian width for GT heatmaps
EMA_ALPHA = 0.999     # Exponential moving average smoothing
GRAD_CLIP = 5.0       # Gradient clipping threshold
```

### Datasets Supported

```python
DATASET_VALIDATION_ITERATIONS = {
    'tabletennis': 16,    # Table detection
    'tabletennis': 500,   # Ball detection
    'tthq': 32,           # Table detection
    'tthq': 1000,         # Ball detection
    'blurball': 2000,     # Ball detection (synthetic)
}
```

## Key Differences: Table vs Ball Detection

| Feature | Table | Ball |
|---------|-------|------|
| **Input Channels** | 3 (RGB) | 9 (3 frames × RGB) |
| **Output Channels** | 13 | 1 + optional 2-class |
| **Temporal Context** | No | Yes |
| **First Layer Adaptation** | No | Yes (weights replicated 3x) |
| **Output Layer Adaptation** | Average 19→13 | Average 19→1 |
| **Pretraining Available** | ImageNet only | ImageNet + BlurBall |
| **Visibility Classification** | No | Optional |
| **Loss Function** | Weighted MSE | MSE + optional CrossEnt |

## Pretraining Details

### ImageNet Pretraining (Applied to All Models)
```python
model = torch.hub.load(
    'KieDani/SegformerPlusPlus',
    'segformer_plusplus',
    pretrained=True,       # Loads ImageNet weights
    backbone=model_size,   # 'b0' to 'b5'
    tome_strategy='bsm_hq', # Token merging for efficiency
    out_channels=19,       # Cityscapes classes
)
```

### Ball Detection Domain Pretraining
```python
# Optional: Load BlurBall-pretrained weights
if pretraining and model_size == "b2":
    weights_file = weights_path / 'pretraining_blurball' / 'segformerpp_b2' / 'model.pt'
    state_dict = torch.load(weights_file)['model_state_dict']
    model.load_state_dict(state_dict)
```

## Output Post-Processing

### Heatmap to Keypoint Position

```python
from balldetection.helper_balldetection import extract_position_torch_gaussian

# After model inference
pred_heatmap = model(image)  # Shape: (B, 1, H/4, W/4)

# Extract peak positions
positions = extract_position_torch_gaussian(
    pred_heatmap,
    width=1920,   # Original image width
    height=1088   # Original image height
)
# Returns: keypoint positions in original image coordinates
# Shape: (B, 2) for ball [x, y]
```

## Performance Metrics

### Evaluation Metrics
```python
# PCK: Percentage of Correct Keypoints
# Threshold: keypoint within fixed pixel distance

# Average Distance
# Mean Euclidean distance between predicted and GT positions

# Visible/Invisible Ratio (Ball Detection)
# For ball visibility classification accuracy
```

## Memory & Speed Reference

| Model | Parameters | Memory (GB) | Speed (fps) | GPU |
|-------|-----------|---|---|---|
| B0 | 3.7M | ~1 | 120+ | Mobile |
| B1 | 13.2M | ~3 | 60 | RTX2070 |
| B2 | 27.7M | ~6 | 30 | RTX2070 |
| B3 | 47.7M | ~10 | 15 | RTX2080Ti |
| B4 | 82.0M | ~16 | 8 | RTX2080Ti |
| B5 | 151M | ~28 | 3 | RTX2080Ti |

*Approximate values; actual performance depends on image resolution and hardware*

## Common Issues & Solutions

### Issue: Input shape mismatch
```python
# Wrong
image = torch.randn(3, 1600, 896)  # Missing batch dimension

# Correct
image = torch.randn(1, 3, 1600, 896)  # (B, C, H, W)
```

### Issue: Output resolution unexpected
```python
# Remember: Model always outputs at 1/4 input resolution
# Input: (B, 3, 1600, 896)
# Output: (B, 13, 400, 224)  <- NOT full resolution!

# Need full resolution? Interpolate:
output_full = torch.nn.functional.interpolate(
    output_quarter,
    size=(1600, 896),
    mode='bilinear'
)
```

### Issue: Ball detection returns (output, None)
```python
# If classify_invisible=False (default)
if cls_output is not None:
    visible_class = cls_output
else:
    print("Visibility classification not enabled")
```

### Issue: Weight loading fails for ball detection
```python
# Check: Multi-frame input layer may not match saved weights
# When loading a table-detection model into ball-detection:
# - Table: Conv2d(3, ...) 
# - Ball: Conv2d(9, ...)
# Solution: Don't load table weights into ball model
```

---

## References & Links
- **Paper**: "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers"
- **Implementation**: KieDani/SegformerPlusPlus (torch.hub)
- **Config Files**: 
  - [tabledetection/config.py](tabledetection/config.py)
  - [balldetection/config.py](balldetection/config.py)
