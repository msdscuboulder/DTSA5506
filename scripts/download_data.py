#!/usr/bin/env python3
"""
Download NABirds Dataset

The NABirds dataset requires requesting access from Cornell Lab of Ornithology.
This script helps download and extract the dataset once you have access.

Usage:
    python download_data.py --output-dir ./data/raw

If you don't have the dataset yet:
    1. Go to https://dl.allaboutbirds.org/nabirds
    2. Request access (usually granted within 24 hours)
    3. Download the archive manually, or use this script with the download URL
"""

import argparse
import os
import sys
import zipfile
import tarfile
from pathlib import Path
from urllib.parse import urlparse

try:
    import requests
    from tqdm import tqdm
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


def download_file(url: str, output_path: Path, chunk_size: int = 8192):
    """Download a file with progress bar."""
    if not HAS_REQUESTS:
        print("ERROR: 'requests' and 'tqdm' packages required for downloading.")
        print("Install with: pip install requests tqdm")
        sys.exit(1)

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))

    with open(output_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=output_path.name) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def extract_archive(archive_path: Path, output_dir: Path):
    """Extract zip or tar archive."""
    print(f"Extracting {archive_path.name}...")

    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path, 'r') as zf:
            zf.extractall(output_dir)
    elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
        with tarfile.open(archive_path, 'r:*') as tf:
            tf.extractall(output_dir)
    else:
        print(f"Unknown archive format: {archive_path.suffix}")
        return False

    print(f"Extracted to {output_dir}")
    return True


def verify_dataset(data_dir: Path) -> bool:
    """Verify that the dataset has the expected structure."""
    required_files = [
        'images.txt',
        'image_class_labels.txt',
        'train_test_split.txt',
        'classes.txt',
        'bounding_boxes.txt',
    ]

    # Check if files are directly in data_dir or in a subdirectory
    check_dir = data_dir
    if not (data_dir / 'images.txt').exists():
        # Look for nabirds subdirectory
        subdirs = [d for d in data_dir.iterdir() if d.is_dir()]
        for subdir in subdirs:
            if (subdir / 'images.txt').exists():
                check_dir = subdir
                break

    missing = []
    for f in required_files:
        if not (check_dir / f).exists():
            missing.append(f)

    if missing:
        print(f"WARNING: Missing files: {missing}")
        return False

    # Check for images directory
    if not (check_dir / 'images').exists():
        print("WARNING: 'images' directory not found")
        return False

    print(f"Dataset verified at: {check_dir}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Download and extract NABirds dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # If you have a download URL:
    python download_data.py --url "https://..." --output-dir ./data/raw

    # If you already downloaded the archive:
    python download_data.py --archive ./nabirds.tar.gz --output-dir ./data/raw

    # Just verify an existing dataset:
    python download_data.py --verify ./data/raw/nabirds

How to get the dataset:
    1. Visit https://dl.allaboutbirds.org/nabirds
    2. Fill out the access request form
    3. You'll receive a download link via email (usually within 24 hours)
        """
    )

    parser.add_argument('--url', type=str,
                       help='Direct download URL for NABirds dataset')
    parser.add_argument('--archive', type=str,
                       help='Path to already-downloaded archive file')
    parser.add_argument('--output-dir', type=str, default='./data/raw',
                       help='Directory to extract dataset to')
    parser.add_argument('--verify', type=str,
                       help='Verify an existing dataset directory')
    parser.add_argument('--keep-archive', action='store_true',
                       help='Keep the archive file after extraction')

    args = parser.parse_args()

    # Just verify existing dataset
    if args.verify:
        verify_path = Path(args.verify)
        if verify_dataset(verify_path):
            print("Dataset verification: PASSED")
            sys.exit(0)
        else:
            print("Dataset verification: FAILED")
            sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_path = None

    # Download if URL provided
    if args.url:
        # Determine filename from URL
        parsed = urlparse(args.url)
        filename = os.path.basename(parsed.path) or 'nabirds.tar.gz'
        archive_path = output_dir / filename

        print(f"Downloading NABirds dataset...")
        download_file(args.url, archive_path)

    # Use existing archive
    elif args.archive:
        archive_path = Path(args.archive)
        if not archive_path.exists():
            print(f"ERROR: Archive not found: {archive_path}")
            sys.exit(1)

    # No URL or archive - print instructions
    else:
        print("=" * 60)
        print("NABirds Dataset Download Instructions")
        print("=" * 60)
        print()
        print("The NABirds dataset requires requesting access from Cornell.")
        print()
        print("Steps:")
        print("  1. Visit: https://dl.allaboutbirds.org/nabirds")
        print("  2. Fill out the access request form")
        print("  3. Wait for email with download link (usually < 24 hours)")
        print("  4. Run this script again with the download URL:")
        print()
        print(f'     python {sys.argv[0]} --url "YOUR_DOWNLOAD_URL" --output-dir {args.output_dir}')
        print()
        print("  Or download manually and run:")
        print()
        print(f'     python {sys.argv[0]} --archive /path/to/nabirds.tar.gz --output-dir {args.output_dir}')
        print()
        sys.exit(0)

    # Extract archive
    if archive_path:
        extract_archive(archive_path, output_dir)

        # Clean up archive if requested
        if not args.keep_archive and args.url:
            print(f"Removing archive: {archive_path}")
            archive_path.unlink()

    # Verify
    if verify_dataset(output_dir):
        print("\nDataset ready!")
        print(f"Location: {output_dir.absolute()}")
    else:
        print("\nWARNING: Dataset may be incomplete. Check the output directory.")


if __name__ == '__main__':
    main()
