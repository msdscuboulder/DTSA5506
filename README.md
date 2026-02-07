# NABirds: Deep Learning for North American Bird Species Identification

A deep learning project for classifying 555 North American bird species using transfer learning with the NABirds dataset.

## Results

| Model | Top-1 Accuracy | Top-5 Accuracy | Parameters |
|-------|----------------|----------------|------------|
| EfficientNet-B3 | 76.54% | 94.69% | ~12M |
| ViT-B/16 | ~85% | ~97% | ~86M |

---

## Quick Start

### One-Command Setup

The easiest way to get started is using the wrapper script:

```bash
# Make executable
chmod +x run.sh

# Interactive menu
./run.sh

# Or run specific steps
./run.sh setup            # Set up Python venv + Node.js
./run.sh download [URL]   # Download/extract NABirds dataset
./run.sh preprocess       # Preprocess raw data
./run.sh train            # Train a model
./run.sh serve            # Start inference server + web app
```

### Prerequisites

- **Python 3.9+** with pip
- **Node.js 20+** with npm (required for Next.js 16)
- **NVIDIA GPU with CUDA** (recommended for training)
- **~20GB disk space** for dataset (~9GB archive + ~9GB images + metadata)

---

## Manual Setup (Step-by-Step)

### Step 1: Set Up Python Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Set Up Node.js Environment

```bash
cd webapp
npm install
cd ..
```

### Step 3: Download NABirds Dataset

The NABirds dataset requires requesting access from Cornell Lab of Ornithology.

**Option A: If you already have the archive**
```bash
# Place archive in data/raw/ directory, then run:
cp /path/to/nabirds.zip data/raw/archive.zip
./run.sh download
```

**Option B: Download with URL**
```bash
# Once you have a download URL from Cornell:
./run.sh download "YOUR_DOWNLOAD_URL"
```

**Option C: Get access first**
```bash
# This will print instructions for requesting access
./run.sh download
```

**How to get access:**
1. Visit https://dl.allaboutbirds.org/nabirds
2. Fill out the access request form
3. Wait for email with download link (usually < 24 hours)

### Step 4: Preprocess Data

```bash
python training/nabirds-data-prep.py \
    --data-dir data/raw \
    --output-dir data/processed
```

This crops images to bounding boxes and organizes into train/val splits.

### Step 5: Train a Model

**Option A: Jupyter Notebook (recommended for learning)**
```bash
jupyter notebook training/nabirds_training.ipynb      # EfficientNet-B3
jupyter notebook training/nabirds_training_vit.ipynb  # ViT-B/16
```

**Option B: Command Line**
```bash
# Train EfficientNet-B3 (~3 hours on single GPU)
python training/train_local.py --model efficientnet_b3 --data-dir data/processed

# Train ViT-B/16 (~8 hours on single GPU)
python training/train_local.py --model vit_b_16 --data-dir data/processed
```

### Step 6: Start Inference Server

ONNX export happens automatically at the end of training. Your models will be at:
- `models/nabirds_classifier.onnx` (CNN)
- `models/nabirds_classifier_vit.onnx` (ViT)

```bash
# For CNN model (port 8000)
python inference/server.py --model models/nabirds_classifier.onnx --port 8000

# For ViT model (port 8001) - in another terminal
python inference/server.py --model models/nabirds_classifier_vit.onnx --port 8001
```

### Step 7: Run Web Application

```bash
cd webapp

# Configure inference URLs
echo "INFERENCE_URL_CNN=http://localhost:8000/v2/models/nabirds_classifier/infer" > .env.local
echo "INFERENCE_URL_VIT=http://localhost:8001/v2/models/nabirds_classifier_vit/infer" >> .env.local

# Start the app
npm run dev
```

Open http://localhost:3000 and upload a bird photo!

---

## Repository Structure

```
nabirds-classifier/
├── run.sh                    # Main wrapper script (start here!)
├── README.md
├── requirements.txt
│
├── scripts/
│   └── download_data.py      # Dataset download helper
│
├── training/
│   ├── nabirds_training.ipynb        # EfficientNet-B3 notebook
│   ├── nabirds_training_vit.ipynb    # ViT-B/16 notebook
│   ├── nabirds-data-prep.py          # Data preprocessing
│   ├── train_local.py                # CLI training (both models)
│   └── README.md
│
├── inference/
│   └── server.py             # Flask server (Triton-compatible API)
│
├── webapp/                   # Next.js web application
│   ├── src/app/              # Pages + API routes
│   ├── src/lib/              # Utils + class names
│   └── package.json
│
├── data/                     # Dataset (created by scripts)
│   ├── classes.txt           # 555 class names
│   └── sample_images/        # Example images
│
└── models/                   # Trained models (you create these)
    └── README.md
```

---

## Model Specifications

### Input/Output

| Direction | Name | Data Type | Shape | Notes |
|-----------|------|-----------|-------|-------|
| Input | `input` | FP32 | `[batch, 3, 224, 224]` | NCHW, ImageNet normalized |
| Output | `output` | FP32 | `[batch, 555]` | Raw logits (apply softmax) |

### Training Hyperparameters

| Parameter | EfficientNet-B3 | ViT-B/16 |
|-----------|-----------------|----------|
| Learning Rate | 1e-4 | 3e-5 |
| Weight Decay | 1e-4 | 0.05 |
| Batch Size | 32 | 64 |
| Epochs | 50 | 50 |
| Label Smoothing | 0.1 | 0.1 |
| Optimizer | AdamW | AdamW |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR |

---

## References

- Van Horn, G., et al. (2015). "Building a Bird Recognition App and Large Scale Dataset With Citizen Scientists." CVPR.
- Tan, M., & Le, Q. (2019). "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." ICML.
- Dosovitskiy, A., et al. (2021). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." ICLR.
- [NABirds Dataset](https://dl.allaboutbirds.org/nabirds)

## License

This project is for educational purposes. The NABirds dataset has its own license - please review before use.
