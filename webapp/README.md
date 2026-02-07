# NABirds Web Application

Interactive web interface for identifying North American bird species.

## Features

- **Drag-and-drop upload** - Easy image upload
- **Bounding box selection** - Draw a box around the bird for better accuracy
- **Model selection** - Choose between CNN (faster) or ViT (more accurate)
- **Top-5 predictions** - See confidence scores for likely species
- **Responsive design** - Works on desktop and mobile

## Quick Start

```bash
# Install dependencies
npm install

# Create environment config (optional - defaults to localhost)
echo "INFERENCE_URL_CNN=http://localhost:8000/v2/models/nabirds_classifier/infer" > .env.local
echo "INFERENCE_URL_VIT=http://localhost:8001/v2/models/nabirds_classifier_vit/infer" >> .env.local

# Start dev server
npm run dev
```

Then open http://localhost:3000

**Note:** The inference server must be running for classification to work. Start it with:
```bash
python ../inference/server.py --model ../models/nabirds_classifier.onnx --port 8000
```

## Project Structure

```
src/
├── app/
│   ├── page.tsx              # Main UI
│   └── api/
│       ├── classify/route.ts    # Image classification
│       ├── bird-info/route.ts   # LLM bird facts (optional)
│       └── random-bird/route.ts # Random bird from Audubon
├── lib/
│   ├── classNames.json       # 555 class labels
│   └── utils.ts              # Shared utilities
└── __tests__/
    └── utils.test.ts         # Unit tests
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/classify` | POST | Classify bird image (core feature) |
| `/api/random-bird` | GET | Get random bird image from Audubon |
| `/api/bird-info` | POST | Get LLM-generated bird facts (requires config) |

### POST /api/classify

**Form data:**
- `image` - Image file (required)
- `model` - `cnn` or `vit` (optional, default: `cnn`)
- `boundingBox` - JSON with `{x, y, width, height}` (optional)

**Response:**
```json
{
  "predictions": [
    {"className": "Northern Cardinal", "confidence": 0.95, "rank": 1},
    ...
  ],
  "processingTime": 245,
  "model": "EfficientNet-B3 (CNN)"
}
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `INFERENCE_URL_CNN` | CNN model inference endpoint | `http://localhost:8000/v2/models/nabirds_classifier/infer` |
| `INFERENCE_URL_VIT` | ViT model inference endpoint | `http://localhost:8001/v2/models/nabirds_classifier_vit/infer` |

## Development

```bash
# Run dev server
npm run dev

# Run tests
npm test

# Build for production
npm run build
```

## Testing

```bash
# Run all tests
npm test

# Watch mode
npm run test:watch
```
