# SegFormer Model Analysis for Table Tennis Project

## Executive Summary
This project uses **SegFormer++ (SegFormer Plus Plus)**, an advanced semantic segmentation model, for both **ball detection** and **table detection** tasks. The model is loaded from the PyTorch Hub (`KieDani/SegformerPlusPlus`) and fine-tuned for table tennis applications.

---

## 1. MODEL ARCHITECTURE OVERVIEW

### What is SegFormer?
SegFormer is a state-of-the-art semantic segmentation architecture that combines:
- **Efficient Vision Transformer (ViT) Encoder**: Replaces traditional CNNs with transformer-based backbone
- **Simple Lightweight Decoder**: Upsamples features to original resolution
- **Unified Design**: Works with multiple backbone scales (B0-B5)

### What is SegFormer++?
SegFormer++ builds on SegFormer by:
- **Token Merging Strategy (ToMe)**: Reduces computational complexity using "Block-aware Sparse Merging with High Quality" (bsm_hq)
- **Improved Efficiency**: Faster inference without sacrificing accuracy
- **ImageNet Pretraining**: Loads pretrained weights from ImageNet by default
- **Flexible Output Channels**: Can be adapted for different task requirements

---

## 2. ARCHITECTURAL COMPONENTS

```
Input Image (3 or 9 channels) → Backbone Encoder → Decoder Head → Output Heatmap
```

### 2.1 INPUT LAYER
**Table Detection (tabledetection/models/segformer_pp.py):**
- Input: **3 channels** (RGB image)
- Typical resolution: 1920×1088 (b0), 1600×896 (b1/b2), 1280×704 (b3-b5)
- First layer: `self.model.backbone.layers[0][0].projection`
  - Original: Conv2d(3, out_channels, kernel_size, stride, padding)

**Ball Detection (balldetection/models/segformer_pp.py):**
- Input: **3 × in_frames channels** (multi-frame input)
- Default: in_frames=3 → 9 channels total (3 consecutive frames)
- Typical resolution: Same as table detection
- First layer adapted: `self.model.backbone.layers[0][0].projection`
  - Modified: Conv2d(3 × in_frames, out_channels, kernel_size, stride, padding)
  - Weight initialization: Averaged across frames

### 2.2 BACKBONE ENCODER
The transformer-based encoder processes feature hierarchies at multiple scales:

```
Level 0 (High Resolution)  → 1/4 downsampling
Level 1 (Mid Resolution)   → 1/8 downsampling
Level 2 (Lower Resolution) → 1/16 downsampling
Level 3 (Low Resolution)   → 1/32 downsampling
```

Each level produces feature maps with different channel depths depending on model size:

| Model | B0  | B1  | B2   | B3   | B4   | B5   |
|-------|-----|-----|------|------|------|------|
| Params| 3.7M| 13.2M| 27.7M| 47.7M| 82.0M| 151M |
| L0 Channels | 32 | 64 | 64 | 64 | 64 | 64 |
| L1 Channels | 64 | 128 | 128 | 128 | 128 | 128 |
| L2 Channels | 160 | 320 | 320 | 320 | 320 | 320 |
| L3 Channels | 256 | 512 | 512 | 512 | 512 | 512 |

### 2.3 DECODER HEAD
Lightweight but effective decoder that:
1. Takes all 4 pyramid levels from encoder
2. **Upsamples all levels to 1/4 resolution** (matches Level 0 size)
3. **Concatenates all upsampled features**
4. **Applies final segmentation head** (Conv2d layer)

Code structure:
```python
self.model.decode_head.conv_seg  # Final convolution layer
```

**Key characteristics:**
- All decoder branches converge to the same resolution
- This design is simpler than traditional pyramid decoders
- Highly efficient while maintaining accuracy

### 2.4 OUTPUT LAYER

**Table Detection:**
```python
# Original: out_channels=19 (from ImageNet Cityscapes pretraining)
# Modified: self.number_output_channels = 13
self.model.decode_head.conv_seg = nn.Conv2d(
    in_channels,           # From decoder
    13,                    # OUTPUT CHANNELS for table detection
    kernel_size, stride, padding
)
```
- **Output shape**: (batch, 13, H/4, W/4)
- **Resolution**: 1/4 of input (e.g., 1280×704 input → 320×176 output)
- **13 channels**: Representing 4 table corners (x, y per corner) = 8 channels + 5 extra
- **Data type**: Heatmaps (continuous values for keypoint localization)

**Ball Detection:**
```python
# Original: out_channels=19
# Modified: out_channels = 1 (single channel for ball)
self.model.decode_head.conv_seg = nn.Conv2d(
    in_channels,           # From decoder
    1,                     # OUTPUT CHANNEL for ball position heatmap
    kernel_size, stride, padding
)
```
- **Output shape**: (batch, 1, H/4, W/4)
- **Resolution**: 1/4 of input
- **Single channel**: Ball position as continuous heatmap
- **Additional output**: Classification for visibility (if enabled)
  ```python
  # Optional classification branch
  if self.classify_invisible:
      self.visible_classification = torch.nn.Linear(
          in_features=self.model.decode_head.in_channels[-1],  # Features from L3
          out_features=2  # Binary: [invisible, visible]
      )
      # Returns: (seg_heatmap, class_logits)
  ```

---

## 3. MODEL VARIANTS (B0 to B5)

Different sizes provide speed/accuracy tradeoffs:

| Variant | Encoder Depth | FLOPs | Speed | Use Case |
|---------|---------------|-------|-------|----------|
| **B0** | Tiny (2 stages) | ~3B | Very Fast | Real-time, mobile |
| **B1** | Small (2 stages) | ~8B | Fast | Real-time, edge |
| **B2** | Medium (3 stages) | ~17B | Medium | Balanced |
| **B3** | Large (4 stages) | ~33B | Slow | High accuracy |
| **B4** | XLarge (4 stages) | ~62B | Very Slow | Maximum accuracy |
| **B5** | XXLarge (4 stages) | ~95B | Extreme | Research/offline |

**In this project:**
- **Table Detection**: Commonly uses B2 (1600×896 resolution)
- **Ball Detection**: Commonly uses B0 or B2 (adaptive preprocessing)

---

## 4. WEIGHT INITIALIZATION & PRETRAINING

### Base Pretraining
- **Default**: ImageNet pretrained weights (19 output classes from Cityscapes dataset)
- **Source**: `torch.hub.load('KieDani/SegformerPlusPlus', 'segformer_plusplus', pretrained=True)`
- **Applied to**: Backbone encoder (all model sizes)

### Output Layer Adaptation

When adapting from 19 → 13 channels (table) or 19 → 1 channel (ball):

**Table Detection Strategy:**
```python
last_conv = self.model.decode_head.conv_seg
avg_weight = last_conv.weight.mean(dim=0)  # Average across output channels
avg_bias = last_conv.bias.mean()

# Expand averaged weights to new channel count
new_weight = eo.repeat(avg_weight, 'c ... -> n c ...', n=13)
new_bias = eo.repeat(avg_bias, '  -> n', n=13)

# Assign to new layer
self.model.decode_head.conv_seg.weight = nn.Parameter(new_weight)
self.model.decode_head.conv_seg.bias = nn.Parameter(new_bias)
```

**Ball Detection Strategy:**
```python
# Similar averaging, but for single output channel
avg_weight = last_conv.weight.mean(dim=0).unsqueeze(0)
avg_bias = last_conv.bias.mean().unsqueeze(0)
# Creates (1, channels_in, kernel_h, kernel_w) weight matrix
```

### Fine-tuning Pretraining
**Ball Detection** supports domain-specific pretraining:
```python
if self.pretraining and model_size == "b2":
    file_path = weights_path / 'pretraining_blurball' / 'segformerpp_b2' / 'model.pt'
    self.load_state_dict(torch.load(file_path)['model_state_dict'])
    # Loads weights pretrained on BlurBall dataset (synthetic blurred ball data)
```

---

## 5. INPUT/OUTPUT FLOW

### Table Detection Flow

```
RGB Image (H, W, 3)
    ↓
Resize to config resolution: 1920×1088 (B0), 1600×896 (B1/B2), 1280×704 (B3+)
    ↓
Normalize (ImageNet stats)
    ↓
SegFormer++ Backbone (4 levels of features)
    ↓
SegFormer++ Decoder (concatenate all levels at 1/4 res)
    ↓
Conv2d layer: (in_channels) → 13 channels
    ↓
Output: (batch_size, 13, H/4, W/4)
    ↓
Interpolate to exact heatmap height (heat_H, heat_W)
    ↓
Loss: Weighted MSE between predicted and GT heatmap
```

Example with B2 model at 1600×896:
```
Input:  (1, 3, 1600, 896)
    ↓
Encoder output at L0: (1, 64, 400, 224)    [1/4 resolution]
Encoder output at L1: (1, 128, 200, 112)   [1/8 resolution]
Encoder output at L2: (1, 320, 100, 56)    [1/16 resolution]
Encoder output at L3: (1, 512, 50, 28)     [1/32 resolution]
    ↓
Decoder (upsample all to 1/4):  (1, 64+128+320+512, 400, 224) = (1, 1024, 400, 224)
    ↓
Conv2d(1024 → 13):  (1, 13, 400, 224)
    ↓
Bilinear interpolate to GT heatmap size
```

### Ball Detection Flow

```
3 Consecutive Frames (3×H, 3×W, 3) [stacked channel-wise]
    ↓
Reshape to (H, W, 9 channels)  [3 frames × 3 RGB channels]
    ↓
Resize to config resolution
    ↓
Modified first Conv2d: (9 channels) → (out_channels)
[Weight averaged from RGB pretraining and replicated across 3 frames]
    ↓
SegFormer++ Backbone & Decoder (same as table detection)
    ↓
Conv2d layer: (in_channels) → 1 channel (ball heatmap)
    ↓
Output Tuple:
  - seg_output: (batch_size, 1, H/4, W/4)     [ball position heatmap]
  - cls_output: (batch_size, 2) [optional]    [visibility classification]
    ↓
Post-processing: Extract peak position from heatmap
```

---

## 6. TOKEN MERGING STRATEGY (ToMe)

The `tome_strategy='bsm_hq'` parameter optimizes inference:

**Block-aware Sparse Merging with High Quality (bsm_hq):**
- Dynamically reduces token count during attention layers
- Preserves high-quality tokens (bounding boxes, edges)
- **Result**: 20-30% faster inference, <1% accuracy drop
- **Trade-off**: Minimal memory savings vs. speed gains

---

## 7. PROJECT-SPECIFIC USAGE

### File Locations
- **Table Detection**: [tabledetection/models/segformer_pp.py](tabledetection/models/segformer_pp.py)
- **Ball Detection**: [balldetection/models/segformer_pp.py](balldetection/models/segformer_pp.py)

### Instantiation

**Table Detection:**
```python
from tabledetection.models.segformer_pp import Segformer_pp
model = Segformer_pp(model_size='b2', pretraining=False)
output = model(image)  # Returns tensor of shape (B, 13, H/4, W/4)
```

**Ball Detection:**
```python
from balldetection.models.segformer_pp import Segformer_pp
model = Segformer_pp(
    in_frames=3,              # 3 consecutive frames
    model_size='b2',
    pretraining=False,        # Or True to load BlurBall weights
    classify_invisible=True   # Optional: predict ball visibility
)
seg_out, cls_out = model(image)  
# seg_out: (B, 1, H/4, W/4)  - ball heatmap
# cls_out: (B, 2) or None     - visibility class
```

### Training Configuration

**Table Detection** ([tabledetection/config.py](tabledetection/config.py)):
```python
# Resolution mapping by model size
if model_name in ['segformerpp_b0']:
    image_resolution = (1920, 1088)
elif model_name in ['segformerpp_b1', 'segformerpp_b2']:
    image_resolution = (1600, 896)
elif model_name in ['segformerpp_b3', 'segformer_b4', 'segformer_b5']:
    image_resolution = (1280, 704)

BATCH_SIZE = 4
NUM_EPOCHS = 700
LR = 1e-3 (default)
HEATMAP_SIGMA = 6.0 (default)  # Gaussian width for ground truth heatmaps
```

**Ball Detection** ([balldetection/config.py](balldetection/config.py)):
```python
# Same resolution mapping
in_frames = 3  # Default temporal context
BATCH_SIZE = 4
NUM_EPOCHS = 10 (BlurBall) or 50 (TTHQ/TableTennis)
LR = 1e-3
HEATMAP_SIGMA = 6.0
use_invis = True  # Train visibility classification
```

### Training Process

Both detection tasks use **Exponential Moving Average (EMA)** for model smoothing:

```python
model, ema_model, best_pck = train(
    model, ema_model, trainloader, optimizer, writer, epoch, config, best_pck, valloader
)

def train(...):
    for i, (image, heatmap, ...) in enumerate(trainloader):
        pred = model(image)
        pred = torch.nn.functional.interpolate(pred, size=(heat_H, heat_W), mode='bilinear')
        loss = weighted_mse_loss(pred, heatmap, visibilities)
        loss.backward()
        optimizer.step()
        
        # Update EMA model (exponential smoothing)
        ema_model = update_ema(model, ema_model, alpha=0.999)
```

### Loss Functions

**Weighted MSE Loss:**
- Focuses on visible keypoints (table corners or ball)
- Downweights invisible regions
- Applied to heatmap predictions

**Optional Classification Loss (Ball Detection):**
- CrossEntropyLoss for visibility prediction
- Weighted by class imbalance (10:1 for visible:invisible)
- Weight = 2 × (1 - segmentation_weight)

### Validation Metrics

- **PCK (Percentage of Correct Keypoints)**: Keypoint within threshold distance
- **Average Distance**: Mean Euclidean distance to ground truth
- **Visibility Accuracy**: Classification accuracy for visible/invisible

---

## 8. KEY TECHNICAL INSIGHTS

### Multi-Frame Ball Detection
```python
# Original RGB weights: shape (out_ch, 3, kernel_h, kernel_w)
# New weights for 9-channel input: shape (out_ch, 9, kernel_h, kernel_w)

# Weight replication strategy:
new_weight = torch.cat([first_conv.weight for _ in range(in_frames)], dim=1) / in_frames
# Averages the RGB weights across all 3 frames
```

This allows temporal context while initializing from pretrained RGB-only weights.

### Output Resolution
All models output at **1/4 of input resolution** (due to backbone design):
- Input upsampling happens before model (via config resolution)
- Model output is further interpolated to exact required size
- This design balances efficiency and detail preservation

### Transfer Learning Strategy
1. **Start with ImageNet/Cityscapes pretrained weights** (19 channels)
2. **Adapt output layer** by averaging weights across channels
3. **Replicate for multi-frame** by concatenating weights and normalizing
4. **Fine-tune entire network** on target task (table/ball detection)
5. **Optional: Use domain-specific pretraining** (e.g., BlurBall for ball detection)

---

## 9. ARCHITECTURE DIAGRAM

```
┌─────────────────────────────────────────────────────────────┐
│                     INPUT: 3×H×W or 9×H×W                  │
└────────────┬────────────────────────────────────────────────┘
             │
       ┌─────▼──────┐
       │ Normalize  │ ImageNet preprocessing
       └─────┬──────┘
             │
    ┌────────▼────────────────────┐
    │  Modified First Conv2d Layer │ 3 or 9 channels → features
    │   (Adapted for frame count)  │
    └────────┬────────────────────┘
             │
    ┌────────▼──────────────────────────────┐
    │   Transformer Backbone Encoder         │
    │   (ViT-style, 4 hierarchical levels)   │
    │                                        │
    │  L0: 1/4 res (64-64 channels)          │
    │  L1: 1/8 res (128-128 channels)        │
    │  L2: 1/16 res (320-320 channels)       │
    │  L3: 1/32 res (512-512 channels)       │
    │                                        │
    └────────┬──────────────────────────────┘
             │
    ┌────────▼──────────────────────────────┐
    │        Decoder Head                    │
    │   • Upsample L1, L2, L3 to L0 size    │
    │   • Concatenate all: (1024 features)  │
    │   • Single decoder branch              │
    └────────┬──────────────────────────────┘
             │
    ┌────────▼──────────────────────┐
    │  Final Conv2d Segmentation    │
    │  Head (adapted channels)      │
    │  • Table: 13 channels         │
    │  • Ball: 1 channel            │
    └────────┬──────────────────────┘
             │
    ┌────────▼──────────────────────┐
    │   Output at 1/4 resolution    │
    │   • (B, 13, H/4, W/4) [table] │
    │   • (B, 1, H/4, W/4) [ball]   │
    └────────┬──────────────────────┘
             │
    ┌────────▼──────────────────────┐
    │  Bilinear Interpolation       │
    │  to exact target resolution   │
    └────────┬──────────────────────┘
             │
    ┌────────▼──────────────────────┐
    │   Heatmap/Segmentation Output │
    └────────────────────────────────┘
```

---

## 10. SUMMARY TABLE

| Aspect | Table Detection | Ball Detection |
|--------|---|---|
| **Input Channels** | 3 (RGB) | 9 (3 frames × 3 RGB) |
| **Output Channels** | 13 (4 corners × 3 + 1) | 1 (ball position) |
| **Model Sizes** | B0-B5 | B0-B5 |
| **Resolution** | 1920×1088 (B0), 1600×896 (B1/B2), 1280×704 (B3+) | Same |
| **Output Resolution** | 1/4 of input | 1/4 of input |
| **Pretraining** | ImageNet (fixed) | ImageNet + optional BlurBall |
| **Loss** | Weighted MSE | MSE + optional CrossEntropy |
| **Special Features** | None | Multi-frame input, optional visibility classification |
| **EMA Smoothing** | Yes (α=0.999) | Yes (α=0.999) |

---

## References
- **SegFormer Paper**: "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers" (NIPS 2021)
- **SegFormer++ Implementation**: [KieDani/SegformerPlusPlus](https://github.com/KieDani/SegformerPlusPlus)
- **Token Merging (ToMe)**: Reduces computational overhead while maintaining accuracy
