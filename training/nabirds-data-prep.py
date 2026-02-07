#!/usr/bin/env python3
"""
NABirds Data Preparation Script

Prepares the NABirds dataset for PyTorch training by:
1. Parsing metadata files (classes, images, labels, train/test split, bounding boxes)
2. Cropping images to bounding boxes (focuses on bird, removes background)
3. Resizing cropped images to 256x256
4. Organizing into PyTorch ImageFolder structure (train/val)

Usage:
    python training/nabirds-data-prep.py --data-dir data/raw --output-dir data/processed
"""

import os
import sys
import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# Configuration
TARGET_SIZE = 256
BBOX_PADDING = 0.1  # 10% padding around bounding box
JPEG_QUALITY = 95


def parse_classes(filepath):
    """Parse classes.txt: <class_id> <class_name>"""
    classes = {}
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    class_id, class_name = parts
                    # Clean class name for folder (replace spaces with underscores)
                    classes[class_id] = class_name.replace(' ', '_')
            except Exception as e:
                print(f"Warning: Skipping malformed line {line_num} in {filepath}: {e}")
    return classes


def parse_images(filepath):
    """Parse images.txt: <image_id> <image_path>"""
    images = {}
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split(' ', 1)
                if len(parts) == 2:
                    image_id, image_path = parts
                    images[image_id] = image_path
            except Exception as e:
                print(f"Warning: Skipping malformed line {line_num} in {filepath}: {e}")
    return images


def parse_image_class_labels(filepath):
    """Parse image_class_labels.txt: <image_id> <class_id>"""
    labels = {}
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split()
                if len(parts) == 2:
                    image_id, class_id = parts
                    labels[image_id] = class_id
            except Exception as e:
                print(f"Warning: Skipping malformed line {line_num} in {filepath}: {e}")
    return labels


def parse_train_test_split(filepath):
    """Parse train_test_split.txt: <image_id> <is_training>"""
    split = {}
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split()
                if len(parts) == 2:
                    image_id, is_training = parts
                    split[image_id] = is_training == '1'
            except Exception as e:
                print(f"Warning: Skipping malformed line {line_num} in {filepath}: {e}")
    return split


def parse_bounding_boxes(filepath):
    """Parse bounding_boxes.txt: <image_id> <x> <y> <width> <height>"""
    bboxes = {}
    with open(filepath, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                parts = line.strip().split()
                if len(parts) == 5:
                    image_id, x, y, w, h = parts
                    bboxes[image_id] = {
                        'x': float(x),
                        'y': float(y),
                        'width': float(w),
                        'height': float(h)
                    }
            except Exception as e:
                print(f"Warning: Skipping malformed line {line_num} in {filepath}: {e}")
    return bboxes


def crop_and_resize_image(image_path, bbox, target_size=256, padding=0.1):
    """
    Crop image to bounding box with padding, then resize.

    Args:
        image_path: Path to source image
        bbox: Dict with x, y, width, height
        target_size: Output size (square)
        padding: Fraction of bbox to add as padding (e.g., 0.1 = 10%)

    Returns:
        PIL Image or None if failed
    """
    try:
        with Image.open(image_path) as img:
            img_width, img_height = img.size

            # Get bounding box
            x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']

            # Add padding
            pad_w = w * padding
            pad_h = h * padding

            # Calculate crop coordinates with padding
            left = max(0, x - pad_w)
            top = max(0, y - pad_h)
            right = min(img_width, x + w + pad_w)
            bottom = min(img_height, y + h + pad_h)

            # Crop to bounding box
            img_cropped = img.crop((left, top, right, bottom))

            # Resize to target size (square)
            img_resized = img_cropped.resize((target_size, target_size), Image.LANCZOS)

            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
            if img_resized.mode != 'RGB':
                img_resized = img_resized.convert('RGB')

            # Return a copy since the original will be closed by context manager
            return img_resized.copy()

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def process_single_image(args):
    """Process a single image (for parallel execution)."""
    image_id, image_info, classes, bboxes, data_dir, output_dir, target_size, padding = args

    image_path = image_info['path']
    class_id = image_info['class_id']
    is_train = image_info['is_train']

    # Get class name and create folder name
    class_name = classes.get(class_id, f"unknown_{class_id}")
    folder_name = f"{class_id}_{class_name}"

    # Determine output split folder
    split = 'train' if is_train else 'val'

    # Create output path
    output_folder = output_dir / split / folder_name
    output_folder.mkdir(parents=True, exist_ok=True)

    # Source image path
    src_path = data_dir / "images" / image_path

    if not src_path.exists():
        return {'status': 'missing', 'image_id': image_id}

    # Get bounding box
    bbox = bboxes.get(image_id)
    if bbox is None:
        return {'status': 'no_bbox', 'image_id': image_id}

    # Process image
    img = crop_and_resize_image(src_path, bbox, target_size, padding)
    if img is None:
        return {'status': 'failed', 'image_id': image_id}

    # Save processed image
    output_filename = f"{image_id}.jpg"
    output_path = output_folder / output_filename
    img.save(output_path, 'JPEG', quality=JPEG_QUALITY)

    return {
        'status': 'success',
        'image_id': image_id,
        'class_id': class_id,
        'split': split,
        'output_path': str(output_path)
    }


def main():
    parser = argparse.ArgumentParser(description='Prepare NABirds dataset for training')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='Path to NABirds data directory (containing images.txt, etc.)')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for processed images')
    parser.add_argument('--target-size', type=int, default=256,
                        help='Target image size (square, default: 256)')
    parser.add_argument('--padding', type=float, default=0.1,
                        help='Bounding box padding fraction (default: 0.1 = 10%%)')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of parallel workers (default: 8)')

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    print("=" * 60)
    print("NABirds Data Preparation")
    print("=" * 60)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Target size: {args.target_size}x{args.target_size}")
    print(f"Bounding box padding: {args.padding * 100:.0f}%")
    print(f"Workers: {args.workers}")

    # Check data directory exists
    if not data_dir.exists():
        print(f"\nError: Data directory not found: {data_dir}")
        sys.exit(1)

    # Parse metadata files
    print("\n--- Parsing metadata files ---")

    classes_file = data_dir / "classes.txt"
    if not classes_file.exists():
        print(f"Error: classes.txt not found in {data_dir}")
        sys.exit(1)

    classes = parse_classes(classes_file)
    print(f"Classes: {len(classes)}")

    images = parse_images(data_dir / "images.txt")
    print(f"Images: {len(images)}")

    labels = parse_image_class_labels(data_dir / "image_class_labels.txt")
    print(f"Labels: {len(labels)}")

    split = parse_train_test_split(data_dir / "train_test_split.txt")
    print(f"Train/test split: {len(split)}")

    bboxes = parse_bounding_boxes(data_dir / "bounding_boxes.txt")
    print(f"Bounding boxes: {len(bboxes)}")

    # Combine metadata
    image_data = {}
    for image_id, image_path in images.items():
        if image_id in labels and image_id in split:
            image_data[image_id] = {
                'path': image_path,
                'class_id': labels[image_id],
                'is_train': split[image_id]
            }

    print(f"Images with complete metadata: {len(image_data)}")

    # Count train/val split
    train_count = sum(1 for v in image_data.values() if v['is_train'])
    val_count = len(image_data) - train_count
    print(f"Train: {train_count}, Val: {val_count}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare arguments for parallel processing
    process_args = [
        (image_id, info, classes, bboxes, data_dir, output_dir,
         args.target_size, args.padding)
        for image_id, info in image_data.items()
    ]

    # Process images in parallel
    print(f"\n--- Processing {len(process_args)} images ---")

    results = {
        'success': 0,
        'missing': 0,
        'no_bbox': 0,
        'failed': 0
    }

    class_counts = {'train': {}, 'val': {}}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_single_image, arg) for arg in process_args]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            result = future.result()
            results[result['status']] += 1

            if result['status'] == 'success':
                split_name = result['split']
                class_id = result['class_id']
                if class_id not in class_counts[split_name]:
                    class_counts[split_name][class_id] = 0
                class_counts[split_name][class_id] += 1

    print(f"\n--- Processing Results ---")
    print(f"Success: {results['success']}")
    print(f"Missing source: {results['missing']}")
    print(f"No bounding box: {results['no_bbox']}")
    print(f"Failed: {results['failed']}")

    # Create metadata files
    print("\n--- Creating metadata files ---")

    # class_to_idx.json
    class_to_idx = {f"{cid}_{classes[cid]}": int(cid) for cid in classes}
    with open(output_dir / "class_to_idx.json", 'w') as f:
        json.dump(class_to_idx, f, indent=2)
    print("Created class_to_idx.json")

    # idx_to_class.json (index -> human-readable name)
    idx_to_class = {int(cid): classes[cid].replace('_', ' ') for cid in classes}
    with open(output_dir / "idx_to_class.json", 'w') as f:
        json.dump(idx_to_class, f, indent=2)
    print("Created idx_to_class.json")

    # dataset_stats.json
    stats = {
        'total_images': results['success'],
        'total_classes': len(classes),
        'train_images': sum(class_counts['train'].values()),
        'val_images': sum(class_counts['val'].values()),
        'target_size': args.target_size,
        'bbox_padding': args.padding,
        'train_class_counts': class_counts['train'],
        'val_class_counts': class_counts['val']
    }
    with open(output_dir / "dataset_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    print("Created dataset_stats.json")

    print(f"\n--- Summary ---")
    print(f"Processed images: {results['success']}")
    print(f"Train images: {stats['train_images']}")
    print(f"Val images: {stats['val_images']}")
    print(f"Output directory: {output_dir}")

    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
