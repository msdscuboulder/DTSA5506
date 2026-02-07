# Trained Models

This directory contains your trained model weights after training.

## Expected Files

After training, you'll have:

| File | Model | Description |
|------|-------|-------------|
| `best_model.pth` | EfficientNet-B3 | Best CNN checkpoint |
| `best_model_vit.pth` | ViT-B/16 | Best ViT checkpoint |
| `nabirds_classifier.onnx` | EfficientNet-B3 | CNN model for inference (~47 MB) |
| `nabirds_classifier_vit.onnx` | ViT-B/16 | ViT model for inference (~330 MB) |
| `training_curves.png` | EfficientNet-B3 | Training visualization |
| `training_curves_vit.png` | ViT-B/16 | Training visualization |
| `class_mapping.json` | Both | Class index to name mapping |

## How to Get Models

ONNX export happens automatically at the end of training.

```bash
# Using the wrapper script
./run.sh train

# Or manually
python training/train_local.py --model efficientnet_b3 --data-dir data/processed
python training/train_local.py --model vit_b_16 --data-dir data/processed
```

## Model Performance

| Model | Top-1 Accuracy | Top-5 Accuracy |
|-------|----------------|----------------|
| EfficientNet-B3 | 76.54% | 94.69% |
| ViT-B/16 | ~85% | ~97% |

## Using the Models

### With the Inference Server

```bash
# Start the inference server
python inference/server.py --model models/nabirds_classifier.onnx --port 8000
```

### With ONNX Runtime Directly

```python
import onnxruntime as ort
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

# Load model
session = ort.InferenceSession('models/nabirds_classifier.onnx')

# Preprocess image
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

image = Image.open('bird.jpg').convert('RGB')
input_tensor = transform(image).unsqueeze(0).numpy()

# Run inference
input_name = session.get_inputs()[0].name
output = session.run(None, {input_name: input_tensor})[0]

# Get predictions
probs = np.exp(output) / np.sum(np.exp(output))  # softmax
top5_idx = np.argsort(probs[0])[-5:][::-1]
```

### Class Labels

Load class names from `data/classes.txt`:

```python
with open('data/classes.txt', 'r') as f:
    classes = {}
    for line in f:
        parts = line.strip().split()
        idx = int(parts[0])
        name = ' '.join(parts[1:])
        classes[idx] = name

# Get predicted class name
predicted_name = classes[top5_idx[0]]
print(f"Predicted: {predicted_name}")
```
