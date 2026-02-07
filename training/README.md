# Training Code

This directory contains all code for training the bird classification models.

## Files Overview

| File | Description |
|------|-------------|
| `nabirds_training.ipynb` | Jupyter notebook for EfficientNet-B3 training |
| `nabirds_training_vit.ipynb` | Jupyter notebook for ViT-B/16 training |
| `nabirds-data-prep.py` | Data preprocessing script (crop, resize, organize) |
| `train_local.py` | Training script (supports single and multi-GPU) |

## Training Approaches

### 1. Jupyter Notebooks (Recommended for learning)

Best for exploration and understanding the training process:

```bash
jupyter notebook nabirds_training.ipynb
```

Features:
- Step-by-step training with explanations
- Visualization of training curves
- Automatic ONNX export
- Resume from checkpoint support

### 2. Training Script

For command-line training:

```bash
# Single GPU
python train_local.py \
    --data-dir /path/to/processed \
    --model efficientnet_b3

# Multi-GPU with torchrun
torchrun --nproc_per_node=4 train_local.py \
    --model vit_b_16 \
    --data-dir /path/to/processed
```

Features:
- Supports both EfficientNet-B3 and ViT-B/16
- Automatic model-specific hyperparameters
- Multi-GPU support via DistributedDataParallel
- Automatic ONNX export and training curves

## Data Preprocessing

Before training, preprocess the raw NABirds dataset:

```bash
python nabirds-data-prep.py \
    --data-dir /path/to/nabirds \
    --output-dir /path/to/processed \
    --workers 8
```

This will:
1. Parse bounding box annotations
2. Crop images to bird regions (+10% padding)
3. Resize to 256x256 pixels
4. Organize into train/val directories by class

## Training Configuration

### EfficientNet-B3 (CNN)

| Parameter | Value |
|-----------|-------|
| Model | `efficientnet_b3` (pretrained on ImageNet) |
| Input Size | 224x224 |
| Batch Size | 32 |
| Learning Rate | 1e-4 |
| Weight Decay | 1e-4 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Label Smoothing | 0.1 |
| Epochs | 50 |

### ViT-B/16 (Transformer)

| Parameter | Value |
|-----------|-------|
| Model | `vit_b_16` (pretrained on ImageNet) |
| Input Size | 224x224 |
| Batch Size | 64 |
| Learning Rate | 3e-5 |
| Weight Decay | 0.05 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Label Smoothing | 0.1 |
| Gradient Clipping | max_norm=1.0 |
| Epochs | 50 |

## Data Augmentation

Training transforms:
- Resize(256) + RandomCrop(224)
- RandomHorizontalFlip(p=0.5)
- RandomRotation(15)
- ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
- RandomErasing(p=0.1)
- Normalize(ImageNet mean/std)

Validation transforms:
- Resize(224)
- Normalize(ImageNet mean/std)

## Expected Results

| Model | Top-1 Accuracy | Top-5 Accuracy | Training Time |
|-------|----------------|----------------|---------------|
| EfficientNet-B3 | ~76-77% | ~94-95% | ~3 hours (1 GPU) |
| ViT-B/16 | ~84-86% | ~96-97% | ~8 hours (1 GPU) |

## Output Files

After training completes, you'll find in `models/`:

| File | Description |
|------|-------------|
| `best_model.pth` / `best_model_vit.pth` | Best checkpoint |
| `latest_checkpoint.pth` / `latest_checkpoint_vit.pth` | Resume checkpoint |
| `nabirds_classifier.onnx` / `nabirds_classifier_vit.onnx` | ONNX model |
| `training_curves.png` / `training_curves_vit.png` | Training plots |
| `class_mapping.json` | Class index mapping |

## Resuming Training

Training automatically resumes from the latest checkpoint if found:

```bash
# Will resume if latest_checkpoint.pth exists
python train_local.py --model efficientnet_b3 --data-dir data/processed

# Or specify a checkpoint
python train_local.py --model efficientnet_b3 --data-dir data/processed \
    --checkpoint models/latest_checkpoint.pth
```
