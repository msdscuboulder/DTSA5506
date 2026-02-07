#!/usr/bin/env python3
"""
Local Training Script for NABirds Classification

Supports both EfficientNet-B3 (CNN) and ViT-B/16 (Transformer) architectures.
Automatically handles both single GPU and multi-GPU training on a single machine.
Uses DistributedDataParallel (DDP) when multiple GPUs are available.

Usage:
    # Train EfficientNet-B3 (CNN):
    python train_local.py --model efficientnet_b3 --data-dir /path/to/data

    # Train ViT-B/16 (Transformer):
    python train_local.py --model vit_b_16 --data-dir /path/to/data

    # Multi-GPU with torchrun:
    torchrun --nproc_per_node=4 train_local.py --model vit_b_16 --data-dir /path/to/data

Features:
    - Supports EfficientNet-B3 and ViT-B/16 architectures
    - Automatic model-specific hyperparameter defaults
    - Automatic single/multi-GPU detection
    - DistributedDataParallel for multi-GPU efficiency
    - Automatic checkpoint resume
    - Synchronized validation metrics
    - Progress tracking
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms, models
from torch.optim.lr_scheduler import CosineAnnealingLR

from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt


# =============================================================================
# Configuration
# =============================================================================

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================================
# Distributed Setup
# =============================================================================

def setup_distributed():
    """Initialize distributed training if multiple GPUs available."""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # Launched with torchrun
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])

        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)

        return rank, world_size, local_rank, True
    else:
        # Single GPU mode
        return 0, 1, 0, False


def cleanup_distributed(distributed):
    """Clean up distributed training."""
    if distributed:
        dist.destroy_process_group()


def is_main_process(rank):
    """Check if this is the main process."""
    return rank == 0


# =============================================================================
# Model Configurations
# =============================================================================

MODEL_CONFIGS = {
    'efficientnet_b3': {
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'batch_size': 32,
    },
    'vit_b_16': {
        'lr': 3e-5,
        'weight_decay': 0.05,
        'batch_size': 64,
    }
}

SUPPORTED_MODELS = list(MODEL_CONFIGS.keys())


# =============================================================================
# Model Definition
# =============================================================================

def create_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create model with custom classification head.

    Args:
        model_name: One of 'efficientnet_b3' or 'vit_b_16'
        num_classes: Number of output classes
        pretrained: Whether to use ImageNet pretrained weights

    Returns:
        PyTorch model with custom classification head
    """
    if model_name == 'efficientnet_b3':
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b3(weights=weights)

        # Freeze early layers (keep last 50 parameter tensors trainable)
        for param in list(model.parameters())[:-50]:
            param.requires_grad = False

        # Replace classifier head
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(1024, num_classes)
        )
    elif model_name == 'vit_b_16':
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(768, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}. Supported: {SUPPORTED_MODELS}")

    return model


# =============================================================================
# Training Functions
# =============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device, epoch, rank, distributed):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    if rank == 0:
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} - Training')
        iterator = pbar
    else:
        iterator = train_loader

    for images, labels in iterator:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if rank == 0:
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

    # Aggregate metrics across all GPUs if distributed
    if distributed:
        metrics = torch.tensor([running_loss, correct, total], dtype=torch.float64, device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        running_loss, correct, total = metrics.tolist()

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device, epoch, rank, distributed):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    top5_correct = 0

    with torch.no_grad():
        if rank == 0:
            pbar = tqdm(val_loader, desc=f'Epoch {epoch} - Validation')
            iterator = pbar
        else:
            iterator = val_loader

        for images, labels in iterator:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            _, top5_pred = outputs.topk(5, 1, True, True)
            top5_correct += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()

            if rank == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })

    # Aggregate metrics across all GPUs if distributed
    if distributed:
        metrics = torch.tensor([running_loss, correct, total, top5_correct],
                              dtype=torch.float64, device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        running_loss, correct, total, top5_correct = metrics.tolist()

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    top5_acc = 100. * top5_correct / total
    return epoch_loss, epoch_acc, top5_acc


def save_checkpoint(model, optimizer, scheduler, epoch, val_acc, val_top5_acc,
                   best_val_acc, history, checkpoint_path, best_path=None, is_best=False):
    """Save training checkpoint."""
    # Unwrap DDP model if necessary
    model_to_save = model.module if hasattr(model, 'module') else model

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_acc': val_acc,
        'val_top5_acc': val_top5_acc,
        'best_val_acc': best_val_acc,
        'history': history
    }

    torch.save(checkpoint, checkpoint_path)

    if is_best and best_path:
        torch.save(checkpoint, best_path)


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, rank=0):
    """Load training checkpoint.

    Note: Only load checkpoints from trusted sources. PyTorch checkpoints use
    pickle which can execute arbitrary code if the file is malicious.
    """
    if not os.path.exists(checkpoint_path):
        return None

    if rank == 0:
        print(f"Loading checkpoint from {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except Exception as e:
        if rank == 0:
            print(f"Error loading checkpoint (file may be corrupted): {e}")
        return None

    # Verify checkpoint has required keys
    required_keys = ['model_state_dict', 'epoch']
    missing_keys = [k for k in required_keys if k not in checkpoint]
    if missing_keys:
        if rank == 0:
            print(f"Invalid checkpoint: missing keys {missing_keys}")
        return None

    # Handle DDP wrapped model
    model_to_load = model.module if hasattr(model, 'module') else model

    try:
        model_to_load.load_state_dict(checkpoint['model_state_dict'])
    except Exception as e:
        if rank == 0:
            print(f"Error loading model state (checkpoint may be incompatible): {e}")
        return None

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except Exception as e:
            if rank == 0:
                print(f"Warning: Could not restore optimizer state: {e}")

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        except Exception as e:
            if rank == 0:
                print(f"Warning: Could not restore scheduler state: {e}")

    return checkpoint


def save_training_curves(history, output_path):
    """Save training curves plot."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Loss plot
    ax1 = axes[0, 0]
    ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
    ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy plot
    ax2 = axes[0, 1]
    ax2.plot(history['train_acc'], label='Train Acc', linewidth=2)
    ax2.plot(history['val_acc'], label='Val Acc (Top-1)', linewidth=2)
    ax2.plot(history['val_top5_acc'], label='Val Acc (Top-5)', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Learning rate plot
    ax3 = axes[1, 0]
    ax3.plot(history['lr'], linewidth=2, color='green')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.set_title('Learning Rate Schedule')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)

    # Overfitting gap
    ax4 = axes[1, 1]
    gap = [t - v for t, v in zip(history['train_acc'], history['val_acc'])]
    ax4.plot(gap, linewidth=2, color='red')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Train - Val Accuracy (%)')
    ax4.set_title('Overfitting Gap')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# =============================================================================
# Main Training Loop
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Local Training for NABirds Classification (Single/Multi-GPU)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train EfficientNet-B3 (uses optimal defaults: lr=1e-4, batch=32):
    python train_local.py --model efficientnet_b3 --data-dir /path/to/data

    # Train ViT-B/16 (uses optimal defaults: lr=3e-5, batch=64):
    python train_local.py --model vit_b_16 --data-dir /path/to/data

    # Override defaults:
    python train_local.py --model efficientnet_b3 --data-dir /path/to/data --lr 5e-5 --batch-size 16
        """
    )
    parser.add_argument('--model', type=str, required=True, choices=SUPPORTED_MODELS,
                       help=f'Model architecture: {", ".join(SUPPORTED_MODELS)}')
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Path to dataset directory (must contain train/ and val/ subdirs)')
    parser.add_argument('--output-dir', type=str, default='./models',
                       help='Directory to save model checkpoints')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Training batch size per GPU (default: model-specific)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (default: model-specific)')
    parser.add_argument('--weight-decay', type=float, default=None,
                       help='Weight decay (default: model-specific)')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loading workers per GPU')
    parser.add_argument('--resume', action='store_true',
                       help='Resume from latest checkpoint')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to specific checkpoint to resume from')

    args = parser.parse_args()

    # Apply model-specific defaults
    model_config = MODEL_CONFIGS[args.model]
    if args.lr is None:
        args.lr = model_config['lr']
    if args.weight_decay is None:
        args.weight_decay = model_config['weight_decay']
    if args.batch_size is None:
        args.batch_size = model_config['batch_size']

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. This script requires GPU(s).")
        sys.exit(1)

    # Setup distributed training
    rank, world_size, local_rank, distributed = setup_distributed()
    device = torch.device(f'cuda:{local_rank}')

    if rank == 0:
        print(f"\nModel: {args.model}")
        print(f"Learning rate: {args.lr}")
        print(f"Weight decay: {args.weight_decay}")
        if distributed:
            print(f"Multi-GPU training with {world_size} GPUs")
            print(f"Batch size per GPU: {args.batch_size}")
            print(f"Effective batch size: {args.batch_size * world_size}")
        else:
            print(f"Single GPU training")
            print(f"Using device: {torch.cuda.get_device_name(0)}")
            print(f"Batch size: {args.batch_size}")

    # Setup directories (only rank 0)
    if rank == 0:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = Path(args.output_dir)

    # Wait for rank 0 to create directories
    if distributed:
        dist.barrier()

    # Data transforms
    train_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.1)
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    # Create datasets
    train_path = Path(args.data_dir) / 'train'
    val_path = Path(args.data_dir) / 'val'

    if not train_path.exists() or not val_path.exists():
        if rank == 0:
            print(f"ERROR: Data directories not found at {args.data_dir}")
            print(f"Expected structure: {args.data_dir}/train/ and {args.data_dir}/val/")
        cleanup_distributed(distributed)
        sys.exit(1)

    if rank == 0:
        print("Loading datasets...")

    train_dataset = datasets.ImageFolder(root=train_path, transform=train_transforms)
    val_dataset = datasets.ImageFolder(root=val_path, transform=val_transforms)

    num_classes = len(train_dataset.classes)

    if rank == 0:
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Number of classes: {num_classes}")

    # Create data loaders (with or without distributed sampler)
    if distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False
        )
        shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if args.num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False
    )

    # Create model
    if rank == 0:
        print(f"Creating {args.model} model...")

    model = create_model(args.model, num_classes, pretrained=True)
    model = model.to(device)

    # Wrap model with DDP if multi-GPU
    if distributed:
        model = DDP(model, device_ids=[local_rank])

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Training state
    start_epoch = 0
    best_val_acc = 0.0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_top5_acc': [],
        'lr': []
    }

    # Model-specific checkpoint names (so CNN and ViT don't overwrite each other)
    checkpoint_suffix = '_vit' if args.model == 'vit_b_16' else ''
    checkpoint_path = output_dir / f'latest_checkpoint{checkpoint_suffix}.pth'
    best_model_path = output_dir / f'best_model{checkpoint_suffix}.pth'

    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)

    if args.resume or args.checkpoint:
        checkpoint = load_checkpoint(checkpoint_path, model, optimizer, scheduler, rank)
        if checkpoint:
            start_epoch = checkpoint['epoch'] + 1
            best_val_acc = checkpoint.get('best_val_acc', 0.0)
            history = checkpoint.get('history', history)
            if rank == 0:
                print(f"Resumed from epoch {checkpoint['epoch'] + 1}")
                print(f"Best validation accuracy so far: {best_val_acc:.2f}%")

    # Training loop
    if rank == 0:
        print("\n" + "="*60)
        print(f"Starting training from epoch {start_epoch + 1} to {args.epochs}")
        print("="*60 + "\n")

    for epoch in range(start_epoch, args.epochs):
        # Set epoch for distributed sampler
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if rank == 0:
            print(f"\nEpoch {epoch + 1}/{args.epochs}")
            print("-"*40)

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch + 1, rank, distributed
        )

        # Validate
        val_loss, val_acc, val_top5_acc = validate(
            model, val_loader, criterion, device, epoch + 1, rank, distributed
        )

        # Update learning rate
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        # Record history and save checkpoints (rank 0 only)
        if rank == 0:
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            history['val_top5_acc'].append(val_top5_acc)
            history['lr'].append(current_lr)

            # Print summary
            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Val Top-5: {val_top5_acc:.2f}%")
            print(f"  Learning Rate: {current_lr:.2e}")

            # Save checkpoints
            is_best = val_acc > best_val_acc
            if is_best:
                best_val_acc = val_acc
                print(f"  *** New best model! ***")

            save_checkpoint(
                model, optimizer, scheduler, epoch, val_acc, val_top5_acc,
                best_val_acc, history, checkpoint_path, best_path=best_model_path,
                is_best=is_best
            )

        # Synchronize all processes
        if distributed:
            dist.barrier()

    # Save class mapping (rank 0 only)
    if rank == 0:
        class_mapping = {
            'idx_to_class': {str(i): c for i, c in enumerate(train_dataset.classes)},
            'class_to_idx': train_dataset.class_to_idx,
            'num_classes': num_classes
        }

        with open(output_dir / 'class_mapping.json', 'w') as f:
            json.dump(class_mapping, f, indent=2)

        # Export to ONNX
        print("\nExporting to ONNX...")
        onnx_suffix = '_vit' if args.model == 'vit_b_16' else ''
        onnx_path = output_dir / f'nabirds_classifier{onnx_suffix}.onnx'

        # Load best model for export
        best_checkpoint = torch.load(best_model_path, map_location='cpu')
        model_to_export = model.module if hasattr(model, 'module') else model
        model_to_export.load_state_dict(best_checkpoint['model_state_dict'])
        model_to_export.eval()
        model_to_export.cpu()

        example_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        torch.onnx.export(
            model_to_export,
            example_input,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        print(f"Saved ONNX model: {onnx_path}")

        # Save training curves
        curves_suffix = '_vit' if args.model == 'vit_b_16' else ''
        curves_path = output_dir / f'training_curves{curves_suffix}.png'
        save_training_curves(history, curves_path)
        print(f"Saved training curves: {curves_path}")

        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
        print(f"Models saved to: {output_dir}")
        print(f"  - {best_model_path.name}")
        print(f"  - {onnx_path.name}")
        print(f"  - {curves_path.name}")
        print(f"  - class_mapping.json")
        print("="*60)

    cleanup_distributed(distributed)


if __name__ == '__main__':
    main()
