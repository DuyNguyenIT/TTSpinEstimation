# Ball Detection Module - Comprehensive Exploration

## 1. Structure

### Module Organization
The `balldetection/` module contains the following files and folders:

```
balldetection/
├── config.py                      # Training configuration class
├── dataset.py                     # Dataset loader classes
├── helper_balldetection.py        # Utility functions for training/inference
├── train.py                       # Main training script
├── transforms.py                  # Data augmentation and preprocessing
└── models/                        # Model architecture implementations
    ├── segformer_pp.py           # SegFormer++ architecture
    ├── vitpose.py                # Vision Transformer Pose architecture
    ├── wasb.py                   # WASB (High-Resolution Network) architecture
    └── compare_speed.py          # Benchmarking script for model speeds
```

### Key Classes & Files
- **[config.py](balldetection/config.py)** - `TrainConfig`: Encapsulates all training hyperparameters, dataset settings, and paths
- **[dataset.py](balldetection/dataset.py)** - Three dataset classes: `TableTennisBall`, `BlurBall`, `TTHQ`
- **[train.py](balldetection/train.py)** - Main training loop with model loading, EMA updates, and validation
- **[helper_balldetection.py](balldetection/helper_balldetection.py)** - Constants and utility functions for position extraction

---

## 2. Purpose & High-Level Approach

### What It Does
The ball detection module localizes the table tennis ball in video frames by predicting a **2D Gaussian heatmap**. Instead of directly predicting ball coordinates, the model outputs a heatmap where pixel intensities represent the probability of the ball being at that location.

### How It Works: Pipeline
1. **Input**: Video frames (with optional temporal context via 1-3 consecutive frames)
2. **Processing**: Frames are resized to model-specific resolution and normalized
3. **Model Forward Pass**: Neural network produces a heatmap (same spatial size but lower resolution than input)
4. **Position Extraction**: Peak detection + Gaussian fitting on the heatmap to get subpixel coordinates
5. **Output**: Ball center coordinates (x, y) with visibility flag

### Visibility Classification
The model can optionally output a **visibility classification** (2 classes: VISIBLE or INVISIBLE) indicating whether the ball is occluded or out of frame. This helps distinguish between:
- `BALL_VISIBLE` (1): Ball is clearly visible
- `BALL_INVISIBLE` (0): Ball is occluded or not visible
- `BALL_OCCLUDED` (-1): Ball is occluded (used in some datasets)

---

## 3. Model Architectures

### Overview
Four model architectures are available, each with different speeds, accuracies, and computational requirements:

### 3.1 SegFormer++ ([balldetection/models/segformer_pp.py](balldetection/models/segformer_pp.py))

**Architecture**: Semantic segmentation backbone with SegFormer++ + custom heads

**Key Features**:
- **Backbone Size Options**: b0, b1, b2, b3, b4, b5 (increasing model capacity)
- **ImageNet Pretraining**: Always loaded from HuggingFace (`KieDani/SegformerPlusPlus`)
- **Token Merging Strategy**: `bsm_hq` (smart merging for efficiency)
- **Multiple Frame Support**: Input convolution adapted for `in_frames` (concatenated RGB channels)

**Resolution Mapping**:
```
segformerpp_b0: (1920, 1088) - Larger resolution
segformerpp_b1: (1600, 896)
segformerpp_b2: (1600, 896)
segformerpp_b3: (1280, 704)
segformer_b4:   (1280, 704)
segformer_b5:   (1280, 704)
```

**Modifications for Ball Detection**:
- First layer expands to accept `in_frames*3` channels
- Final output layer changed from 19 to 1 channel (single ball heatmap)
- Optional classification head for visibility prediction

**Pretraining Options**:
- BlurBall pretraining available for `b0` and `b2`

### 3.2 ViT Pose ([balldetection/models/vitpose.py](balldetection/models/vitpose.py))

**Architecture**: Vision Transformer-based keypoint detection model

**Key Features**:
- **Model Sizes**: `small` (384 dims) and `base` (768 dims)
- **MAE Initialization**: Uses Masked Autoencoders pretraining from `mae_pretrain_vit_{size}.pth`
- **Input Resolution**: (512, 384) for spatial dimensions
- **Deconvolution Head**: 2 layers of deconvolution (4x upsample) for heatmap generation

**Multi-Frame Adaptation**:
- Patch embedding layer expanded to accept `in_frames*3` channels
- Weights initialized by averaging across frame copies

**Special Features**:
- Optional classification head for visibility prediction
- BlurBall pretraining available for `small` model

### 3.3 WASB ([balldetection/models/wasb.py](balldetection/models/wasb.py))

**Architecture**: High-Resolution Network (HRNet) variant

**Key Characteristics**:
- ResNet backbone with **BasicBlock** and **Bottleneck** structures
- **Multiple resolution branches**: Maintains multi-scale representations throughout network
- **Fuse layers**: Combines features from different resolution paths
- Input resolution: (1280, 704)

**Variations**:
- Inspired by wide-shallow branch designs (WASB = Wide And Shallow Branches)
- Similar multi-frame adaptation as other models

### 3.4 Model Architecture Comparison

| Aspect | SegFormer++ | ViT Pose | WASB |
|--------|------------|---------|------|
| **Base Type** | CNN Encoder-Decoder | Transformer | CNN Multi-Branch |
| **Sizes** | b0-b5 | small/base | Fixed |
| **Pretraining** | ImageNet | MAE | Not specified |
| **Temporal** | Yes (frame concat) | Yes (frame concat) | Yes (frame concat) |
| **Visibility Head** | Optional | Optional | Optional |

---

## 4. Training Process

### Configuration ([balldetection/config.py](balldetection/config.py))

**Main TrainConfig Parameters**:

```python
# Learning & Optimization
lr: float                         # Learning rate (default: 1e-3)
BATCH_SIZE: int = 4             # Batch size
NUM_EPOCHS: int                 # 50 for most datasets, 10 for BlurBall
ema_alpha: float = 0.999        # Exponential Moving Average coefficient

# Model Configuration
model_name: str                 # e.g., 'segformerpp_b2', 'vitpose', 'wasb'
in_frames: int ∈ {1, 3}        # Number of temporal frames
model_pretraining: bool         # Load BlurBall pretraining
resolve_invisible: bool         # Classify visible vs invisible balls

# Data & Augmentation
heatmap_sigma: float = 6.0      # Gaussian std for heatmap generation
dataset_name: str               # 'blurball', 'tthq', 'tabletennis'
use_invisible: bool             # Include invisible ball samples in training

# Loss & Metrics
seed: int = 42                  # Random seed
VAL_ITERATIONS: {
    'tabletennis': 500,
    'tthq': 1000,
    'blurball': 2000
}  # Validation frequency
```

**Identifier Generation**:
Creates unique identifier combining all hyperparameters:
```
mn:{model_name}-if:{in_frames}-hs:{heatmap_sigma:.2f}-lr:{lr:.2e}-dn:{dataset_name}-...
```

### Training Loop ([balldetection/train.py](balldetection/train.py))

**Main Training Function** (`run(config)`):

1. **Initialization**:
   - Set random seeds for reproducibility
   - Create TensorBoard writer for logging
   - Load model and EMA model (identical copies initially)
   - Initialize Adam optimizer with learning rate

2. **Dataset Loading**:
   - Load training and validation datasets based on `dataset_name`
   - Apply dataset-specific transforms
   - Create DataLoaders with multi-worker loading

3. **Training Loop** (per epoch):
   ```python
   for epoch in range(1, NUM_EPOCHS + 1):
       for batch in trainloader:
           # Forward pass
           pred_seg, pred_cls = model(image)
           
           # Loss computation
           loss_seg = weighted_mse_loss(pred_seg, heatmap_targets)
           loss_cls = CrossEntropyLoss(pred_cls, visibility_labels)  # if enabled
           loss = weight_seg * loss_seg + weight_cls * loss_cls
           
           # Backward pass
           optimizer.zero_grad()
           loss.backward()
           torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
           optimizer.step()
           
           # EMA update
           ema_model = update_ema(model, ema_model, alpha=0.999)
           
           # Validation at intervals
           if iterations % VAL_ITERATIONS == 0:
               metrics = validate(ema_model, valloader)
               if metrics['pck5'] > best_pck:
                   save_model(ema_model, config, epoch=iterations)
   ```

4. **Exponential Moving Average (EMA)**:
   - Maintains a copy of model weights with exponential smoothing
   - Used as final model for inference (more stable)
   - Update formula: `ema_weight = alpha * ema_weight + (1 - alpha) * current_weight`

### Loss Functions

**Segmentation Loss**: Weighted Mean Squared Error (MSE)
```python
weighted_mse_loss(pred_heatmap, gt_heatmap)
```
- Measures pixel-wise heatmap reconstruction
- Accounts for spatial dimensions in heatmap

**Classification Loss** (optional):
```python
CrossEntropyLoss(pred_visibility, gt_visibility_labels)
- Weight: [10.0, 1.0]  # Penalizes visible misclassification more
```

### Validation Metrics ([balldetection/helper_balldetection.py](balldetection/helper_balldetection.py))

**PCK (Percentage of Correct Keypoints)**:
```python
calculate_pck_fixed_tolerance(pred_pos, gt_pos, gt_min, gt_max, tolerance_pixels)
```
- Measures % of predictions within tolerance distance of ground truth
- Reports: PCK@2px, PCK@5px, PCK@10px
- For BlurBall data: Distance to "streak" (blur trail endpoints) instead of center

**Average Distance**:
```python
average_distance(pred_pos, gt_pos)
```
- Euclidean distance in pixels between prediction and ground truth

**Visibility Accuracies**:
```python
acc_visible_invisible_keypoints(pred_cls, gt_vis)
```
- Classification accuracy for visible and invisible balls separately

### Saved Model Format

Models are saved with metadata in pickle format:
```python
{
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'additional_info': {
        'model_name': str,
        'in_frames': int,
        'image_resolution': tuple,
        'lr': float,
        'dataset_name': str,
        # ... other config parameters
    }
}
```

---

## 5. Inference

### Model Loading & Inference ([inference/inference_balldetection.py](../inference/inference_balldetection.py))

**Load Pretrained Model**:
```python
def load_model(model_path):
    load_dict = torch.load(model_path, map_location='cpu')
    model_name = load_dict['additional_info']['model_name']
    resolution = load_dict['additional_info']['image_resolution']
    in_frames = load_dict['additional_info']['in_frames']
    
    ball_model = get_ball_model(model_name, in_frames, resolution, pretraining=False)
    ball_model.load_state_dict(load_dict['model_state_dict'])
    ball_model.eval()
    transform_ball = get_transforms_ball('test', resolution)
    
    return ball_model, transform_ball
```

**Inference Pipeline**:
1. Load model and test transforms
2. Create test dataset and dataloader
3. For each batch:
   ```python
   with torch.no_grad():
       pred_heatmap, pred_visibility = ball_model(image)  # Shape: (B, 1, H, W)
       pred_positions = extract_position_torch_gaussian(pred_heatmap, WIDTH, HEIGHT)
       # pred_positions: (B, 3) -> (x, y, visibility)
   ```

**Position Extraction** ([balldetection/helper_balldetection.py](balldetection/helper_balldetection.py))

```python
def extract_position_torch_gaussian(heatmaps, image_width, image_height):
    """
    Args:
        heatmaps: (B, H, W) tensor
        image_width, image_height: Original image dimensions (1920, 1080)
    
    Returns:
        positions: (B, 3) array -> (x_img, y_img, visibility)
        - x_img, y_img: Subpixel coordinates scaled to original image
        - visibility: BALL_VISIBLE if heatmap[max] > THRESHOLD else BALL_INVISIBLE
    """
    # 1. Find peak in each heatmap
    max_indices = torch.argmax(heatmaps.view(B, -1), dim=1)
    y_max, x_max = convert_indices_to_coords(max_indices)
    activation = heatmaps[b, y_max[b], x_max[b]]
    visibility = BALL_VISIBLE if activation > THRESHOLD else BALL_INVISIBLE
    
    # 2. Extract 3x3 window around peak with padding
    windows = extract_windows(padded_heatmaps, x_max_padded, y_max_padded, window_size=3)
    
    # 3. Fit 2D Gaussian to window
    # Minimize: mean_squared_error(gaussian(x0, y0, σx, σy), window_values)
    # Using L-BFGS-B optimizer
    result = minimize(gaussian_2d_loss, params_init, method='L-BFGS-B', bounds=bounds)
    x_offset, y_offset, σx, σy = result.x
    
    # 4. Convert subpixel offset to image coordinates
    x_subpixel = x_max - (window_size // 2) + x_offset
    y_subpixel = y_max - (window_size // 2) + y_offset
    
    # 5. Scale from heatmap coordinates to image coordinates
    x_image = (x_subpixel + 0.5) * (image_width / heatmap_width) - 0.5
    y_image = (y_subpixel + 0.5) * (image_height / heatmap_height) - 0.5
    
    return (x_image, y_image, visibility)
```

**Key Points**:
- Gaussian fitting provides **subpixel accuracy**
- Accounts for pixel boundaries with padding
- Scales coordinates from heatmap space back to original image space
- Threshold-based visibility classification

### Pretrained Model Paths
```
weights_path/
└── inference_balldetection/
    ├── segformerpp_b0/model.pt
    ├── segformerpp_b2/model.pt
    ├── wasb/model.pt
    └── vitpose/model.pt
```

---

## 6. Datasets

### 6.1 TTHQ Dataset ([balldetection/dataset.py](balldetection/dataset.py) - `TTHQ` class)

**Purpose**: Table Tennis High Quality - real match data

**Data Storage**:
```
data_path/tthq/
├── ball_detection.csv          # Annotations with columns:
│                                 # video | frame | ball_x | ball_y | ball_flag (2=visible, 0=invisible)
├── 01/, 02/, ..., 10/ (videos)
│   ├── 01_000000.png          # Frame format: {video:02d}_{frame:06d}.png
│   ├── 01_000001.png
│   └── ...
├── table_detection.csv         # Table keypoints (not used in ball detection)
├── camera_matrices.csv         # Camera calibration (for 3D)
└── trajectories.csv            # GT ball trajectories (for 3D)
```

**Dataset Split**:
- **Train**: All videos except [1, 3, 10]
- **Val**: Videos [1, 3, 10], first 50% (downsampled by 10x for speed)
- **Test**: Videos [1, 3, 10], second 50%

**Characteristics**:
- Real-world table tennis matches
- 1920x1080 original resolution
- Annotations include visibility flag (visible=2, invisible=0)
- `VAL_ITERATIONS = 1000` (larger dataset = more frequent validation)

**Loading Example**:
```python
dataset = TTHQ(mode='train', 
               heatmap_sigma=6.0, 
               in_frames=3, 
               transform=train_transforms,
               use_invisible=True)
image, heatmap, ball_coords, max_coords, min_coords, visibility = dataset[0]
```

### 6.2 BlurBall Dataset ([balldetection/dataset.py](balldetection/dataset.py) - `BlurBall` class)

**Purpose**: Synthetically generated data with motion blur for robustness

**Data Storage**:
```
data_path/blurball/
├── 00/
│   ├── frames/
│   │   ├── 000/  (sequence 0)
│   │   │   ├── 00000.png
│   │   │   └── ...
│   │   └── 001/  (sequence 1)
│   └── ...
├── 01/, 02/, ..., 25/ (26 videos total)
│
├── all_csv_annotations/
│   ├── 00_csv_000.csv  # Format: {video:02d}_csv_{seq:03d}.csv
│   │                    # Columns: Frame | Visibility | X | Y | l | theta
│   └── ...
```

**Annotation Columns**:
- `Frame`: Frame number in sequence
- `Visibility`: 1 = visible, 0 = invisible
- `X, Y`: Ball center coordinates
- `l`: Length of motion blur trail
- `theta`: Angle of motion blur trail

**Dataset Split**:
- **Train**: Videos [all except 3, 6, 8, 15, 20, 22, 24]
- **Val/Test**: Videos [3, 6, 8, 15, 20, 22, 24] (split 50/50)

**Blur-Specific Features**:
```python
# For each sample, returns:
(image, heatmap, ball_coords, max_coords, min_coords, visibility)

# Where:
# - max_coords, min_coords: Endpoints of blur trail (used for metric calculation)
# - heatmap: Set to zeros if visibility = BALL_INVISIBLE
# - length metrics based on blur parameters
```

**Characteristics**:
- 26 videos with many sequences each
- Contains both visible and invisible (motion-blurred) balls
- Short training time: `NUM_EPOCHS = 10` (vs 50 for others)
- `VAL_ITERATIONS = 2000` (frequent validation for tuning)

### 6.3 TableTennisBall Dataset (Deprecated)

Currently raises `NotImplementedError` with message:
```
"This dataset is deprecated. Please use the TTHQ dataset instead."
```

Was designed for TTST dataset - may be reimplemented in future.

### Dataset Transforms ([balldetection/transforms.py](balldetection/transforms.py))

**Resize Transform**:
```python
Resize(size=(W, H))  # Resizes image and ball coordinates
```
- Adjusts coordinates for pixel center shift
- Scales ball position proportionally to new size

**Flip Transform**:
```python
Flip(flip_prob=0.5)  # Random horizontal flip
```
- Mirrors image horizontally
- Adjusts ball x-coordinate: `new_x = width - x - 1`

**Get Transform Factory**:
```python
train_transforms = get_transform('train', resolution)
val_transforms = get_transform('val', resolution)
```
- Train: Includes augmentation (flip, normalize)
- Val/Test: Minimal transforms (only normalize)

### Dataset Statistics Example

From typical TTHQ training run:
```
Loaded 12,453 images in train mode
Loaded 1,245 images in val mode
In train set: 11,234 images with visible ball, 1,219 images with invisible ball
```

---

## 7. Key Functions & Their Roles

### Helper Functions ([balldetection/helper_balldetection.py](balldetection/helper_balldetection.py))

#### Position Extraction
- **`extract_position_torch_gaussian(heatmaps, image_width, image_height)`**
  - Extracts ball center from heatmap via Gaussian fitting
  - Returns: (B, 3) array with (x, y, visibility)
  - Most accurate but slower method

#### Metrics Calculation
- **`calculate_pck_fixed_tolerance(preds, gts, gts_min, gts_max, tolerance_pixels)`**
  - Computes Percentage of Correct Keypoints
  - For BlurBall: Measures distance to "streak" (blur endpoints)
  - Returns: Float between 0 and 1

- **`average_distance(predictions, ground_truths)`**
  - Euclidean distance between pred and GT
  - Returns: Float in pixels

- **`distance_to_streak(predictions, ground_truths, streak_min, streak_max)`**
  - Distance to target line segment (for motion blur)
  - Handles both endpoints and line distance

- **`acc_visible_invisible_keypoints(pred_cls, gt_vis)`**
  - Classification accuracy for visibility prediction
  - Returns: (accuracy_visible, accuracy_invisible)

#### Model Training
- **`update_ema(model, ema_model, alpha=0.999)`**
  - Updates EMA copy of model weights
  - Called after each optimization step

- **`weighted_mse_loss(pred, target)`**
  - Custom MSE loss accounting for heatmap properties
  - Weights spatial dimensions appropriately

- **`save_model(model, config, epoch)`**
  - Saves model with metadata from config
  - Creates directories if needed

#### Constants
```python
HEIGHT, WIDTH = 1080, 1920  # Original image evaluation resolution
THRESHOLD = -float('inf')  # Heatmap activation threshold
BALL_VISIBLE = 1
BALL_OCCLUDED = -1
BALL_INVISIBLE = 0
```

### Model Bridge ([balldetection/train.py](balldetection/train.py))

- **`get_model(model_name, in_frames, resolution, pretraining)`**
  - Factory function to instantiate model by name
  - Loads pretraining weights if available
  - Returns model in eval mode ready for inference
  
  ```python
  if 'segformerpp' in model_name:
      model = Segformer_pp(in_frames, model_size, pretraining)
  elif model_name == 'vitpose':
      model = VitPose(in_frames, resolution=resolution, pretraining=pretraining)
  elif model_name == 'wasb':
      model = WASBNet(in_frames, resolution, pretraining)
  ```

### Dataset Bridge

- **`get_transform(mode, resolution)` ([balldetection/transforms.py](balldetection/transforms.py))**
  - Returns transform pipeline composition
  - Mode-specific (train/val/test)

- **Dataset classes** (instantiation parameters):
  ```python
  dataset = TTHQ(
      mode='train',              # 'train', 'val', 'test'
      heatmap_sigma=6.0,         # Gaussian width for heatmap
      in_frames=3,               # 1 or 3 frames
      transform=transforms,      # Optional transform pipeline
      use_invisible=True         # Include invisible ball samples
  )
  ```

---

## 8. Configuration Parameters

### TrainConfig Class Attributes

**Input Data Configuration** ([balldetection/config.py](balldetection/config.py))

```python
self.model_name: str            # Model architecture ('segformerpp_b2', 'vitpose', 'wasb')
self.in_frames: int             # Input frames (1 or 3)
self.dataset_name: str          # Dataset ('blurball', 'tthq', 'tabletennis')
self.heatmap_sigma: float       # Gaussian σ for heatmap (typically 6.0)
self.use_invis: bool            # Include invisible ball samples
```

**Optimization Configuration**

```python
self.lr: float                  # Learning rate (e.g., 1e-3)
self.BATCH_SIZE: int = 4        # Batch size (fixed)
self.NUM_EPOCHS: int            # 50 for most, 10 for blurball
self.seed: int = 42             # Reproducibility
self.ema_alpha: float = 0.999   # EMA smoothing coefficient
```

**Resolution per Model**

```python
self.image_resolution: tuple    # (width, height) specific to model
# Examples:
# segformerpp_b0 → (1920, 1088)
# segformerpp_b2 → (1600, 896)
# vitpose → (1152, 640)
# wasb → (1280, 704)
```

**Validation & Saving**

```python
self.VAL_ITERATIONS: int        # Validation frequency (determined by dataset)
self.logs_path: str             # TensorBoard log directory
self.saved_models_path: str     # Model checkpoint directory
self.ident: str                 # Unique run identifier combining all params
```

**Key Configuration Method**

```python
def get_hparams(self) -> dict:
    """Returns all hyperparameters as dictionary for logging"""
    return {
        'lr': self.lr,
        'batch_size': self.BATCH_SIZE,
        'num_epochs': self.NUM_EPOCHS,
        'model_name': self.model_name,
        'in_frames': self.in_frames,
        'heatmap_sigma': self.heatmap_sigma,
        'ema_alpha': self.ema_alpha,
        'image_resolution': self.image_resolution,
        'dataset_name': self.dataset_name,
        # ... 12 more parameters
    }
```

### Training Command Examples

```bash
# Basic training
python balldetection/train.py --model_name segformerpp_b2 --data tthq --in_frames 3

# With pretraining from BlurBall
python balldetection/train.py --model_name segformerpp_b2 --data tthq --pretraining

# Custom learning rate and heatmap width
python balldetection/train.py --lr 2e-3 --heatmap_sigma 8.0 --model_name vitpose

# Debug mode with temporary output
python balldetection/train.py --debug --folder debug_run --exp_id test1

# With GPU selection
python balldetection/train.py --gpu 1 --model_name wasb
```

### Important Constants for Tuning

**For BlurBall Dataset**:
```python
NUM_EPOCHS = 10         # Short training
VAL_ITERATIONS = 2000   # Validate every 2000 iterations
```

**For TTHQ Dataset**:
```python
NUM_EPOCHS = 50         # Longer training (real data)
VAL_ITERATIONS = 1000   # More frequent validation
```

**For Heatmap Generation**:
```python
heatmap_sigma = 6.0     # Default Gaussian standard deviation
# Larger σ → broader heatmap (more tolerant to small shifts)
# Smaller σ → sharper heatmap (more precise localization)
```

---

## Summary & Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                   TRAINING PIPELINE                         │
└─────────────────────────────────────────────────────────────┘

TrainConfig (config.py)
    ├─ model_name, dataset_name, lr, in_frames, etc.
    
    ↓
Models get_model() (train.py)
    ├─ Segformer_pp (segformer_pp.py)
    ├─ VitPose (vitpose.py)
    └─ WASBNet (wasb.py)
    
    ↓
Datasets (dataset.py)
    ├─ TTHQ (12K+ images, real data)
    ├─ BlurBall (synthetic, motion blur)
    └─ TableTennisBall (deprecated)
    
    ↓
Transforms (transforms.py)
    ├─ Resize → image_resolution
    ├─ Flip (augmentation)
    └─ Normalize
    
    ↓
Training Loop (train.py)
    ├─ Forward: image → heatmap + (optionally visibility)
    ├─ Loss: MSE(pred_heatmap, gt_heatmap)
    ├─ Backprop + clip gradients (max_norm=5.0)
    ├─ EMA update
    │   └─ ema_weight = α·ema + (1-α)·current
    │
    ├─ Every VAL_ITERATIONS:
    │   ├─ Position extraction (Gaussian fitting)
    │   ├─ Calculate PCK@2px, PCK@5px, PCK@10px
    │   └─ Save if best PCK so far
    │
    └─ Repeat NUM_EPOCHS times

┌─────────────────────────────────────────────────────────────┐
│                  INFERENCE PIPELINE                         │
└─────────────────────────────────────────────────────────────┘

load_model() (inference_balldetection.py)
    ├─ Load .pt file with metadata
    ├─ Reconstruct config (model_name, in_frames, resolution)
    └─ Load state_dict into fresh model
    
    ↓
Input frame(s)
    ├─ Apply test_transforms (resize, normalize)
    └─ Stack frames (if in_frames=3: prev + curr + next)
    
    ↓
Model inference
    ├─ image → heatmap (B, 1, H, W)
    └─ (optional) → visibility (B, 2)
    
    ↓
extract_position_torch_gaussian()
    ├─ Find peak in heatmap
    ├─ Fit 2D Gaussian to 3×3 window
    ├─ Get subpixel offset
    ├─ Scale to image coordinates (1920, 1080)
    └─ Return (x, y, visibility)
```

---

## Files Reference Table

| File | Purpose | Key Classes/Functions |
|------|---------|----------------------|
| [config.py](balldetection/config.py) | Training configuration | `TrainConfig`, `_get_image_resolution()` |
| [dataset.py](balldetection/dataset.py) | Data loading | `TTHQ`, `BlurBall`, `TableTennisBall` |
| [train.py](balldetection/train.py) | Training & validation loop | `run()`, `train()`, `val()`, `get_model()` |
| [helper_balldetection.py](balldetection/helper_balldetection.py) | Utilities | `extract_position_torch_gaussian()`, `calculate_pck_fixed_tolerance()`, metrics |
| [transforms.py](balldetection/transforms.py) | Augmentation & preprocessing | `Resize`, `Flip`, `get_transform()` |
| [segformer_pp.py](balldetection/models/segformer_pp.py) | SegFormer++ model | `Segformer_pp` class |
| [vitpose.py](balldetection/models/vitpose.py) | ViT Pose model | `VitPose` class |
| [wasb.py](balldetection/models/wasb.py) | WASB (HRNet) model | `WASBNet` class, blocks |
| [compare_speed.py](balldetection/models/compare_speed.py) | Benchmarking | `compare_speed()` |

