import { NextRequest, NextResponse } from 'next/server';
import sharp from 'sharp';

// Configuration via environment variables
// For local development, set these in .env.local:
//   INFERENCE_URL_CNN=http://localhost:8000/v2/models/nabirds_classifier/infer
//   INFERENCE_URL_VIT=http://localhost:8001/v2/models/nabirds_classifier_vit/infer

const MODEL_ENDPOINTS = {
  cnn: {
    url: process.env.INFERENCE_URL_CNN || 'http://localhost:8000/v2/models/nabirds_classifier/infer',
    name: 'EfficientNet-B3 (CNN)',
  },
  vit: {
    url: process.env.INFERENCE_URL_VIT || 'http://localhost:8001/v2/models/nabirds_classifier_vit/infer',
    name: 'ViT-B/16 (Transformer)',
  },
};

type ModelType = keyof typeof MODEL_ENDPOINTS;

function getInferenceUrl(model: ModelType): string {
  return MODEL_ENDPOINTS[model].url;
}

const IMAGE_SIZE = 224;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

// Class names - loaded from JSON file
import classNames from '@/lib/classNames.json';
const CLASS_NAMES: string[] = classNames;

interface TritonResponse {
  outputs: Array<{
    name: string;
    shape: number[];
    datatype: string;
    data: number[];
  }>;
}

interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface PreprocessResult {
  tensor: Float32Array;
  previewBase64: string;
}

async function preprocessImage(imageBuffer: Buffer, boundingBox?: BoundingBox): Promise<PreprocessResult> {
  let image = sharp(imageBuffer);

  // If bounding box provided, crop to it first (with some padding)
  if (boundingBox && boundingBox.width > 0 && boundingBox.height > 0) {
    const metadata = await image.metadata();
    const imgWidth = metadata.width || 0;
    const imgHeight = metadata.height || 0;

    // Add 10% padding around the bounding box (matching training data prep)
    const padX = Math.round(boundingBox.width * 0.1);
    const padY = Math.round(boundingBox.height * 0.1);

    // Calculate padded crop region, clamped to image bounds
    const left = Math.max(0, boundingBox.x - padX);
    const top = Math.max(0, boundingBox.y - padY);
    const right = Math.min(imgWidth, boundingBox.x + boundingBox.width + padX);
    const bottom = Math.min(imgHeight, boundingBox.y + boundingBox.height + padY);

    const cropWidth = right - left;
    const cropHeight = bottom - top;

    if (cropWidth > 0 && cropHeight > 0) {
      image = image.extract({
        left: left,
        top: top,
        width: cropWidth,
        height: cropHeight,
      });
    }
  }

  // Resize image to 224x224
  const resizedImage = image.resize(IMAGE_SIZE, IMAGE_SIZE, { fit: 'fill' }).removeAlpha();

  // Get preview image as base64 PNG
  const previewBuffer = await resizedImage.clone().png().toBuffer();
  const previewBase64 = `data:image/png;base64,${previewBuffer.toString('base64')}`;

  // Get raw RGB pixels for tensor
  const { data } = await resizedImage
    .raw()
    .toBuffer({ resolveWithObject: true });

  // Convert to float32 tensor with shape [1, 3, 224, 224]
  // Also apply ImageNet normalization
  const tensor = new Float32Array(1 * 3 * IMAGE_SIZE * IMAGE_SIZE);

  for (let c = 0; c < 3; c++) {
    for (let h = 0; h < IMAGE_SIZE; h++) {
      for (let w = 0; w < IMAGE_SIZE; w++) {
        const srcIdx = (h * IMAGE_SIZE + w) * 3 + c;
        const dstIdx = c * IMAGE_SIZE * IMAGE_SIZE + h * IMAGE_SIZE + w;

        // Normalize: (pixel/255 - mean) / std
        const pixelValue = data[srcIdx] / 255.0;
        tensor[dstIdx] = (pixelValue - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
      }
    }
  }

  return { tensor, previewBase64 };
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - maxLogit));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sumExps);
}

function getTopK(probs: number[], k: number): Array<{ index: number; confidence: number }> {
  return probs
    .map((prob, index) => ({ index, confidence: prob }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, k);
}

// Maximum file size: 10MB
const MAX_FILE_SIZE = 10 * 1024 * 1024;

// Validate bounding box values
function validateBoundingBox(bbox: unknown): BoundingBox | undefined {
  if (!bbox || typeof bbox !== 'object') return undefined;

  const b = bbox as Record<string, unknown>;
  const x = Number(b.x);
  const y = Number(b.y);
  const width = Number(b.width);
  const height = Number(b.height);

  // All values must be finite non-negative numbers
  if (!Number.isFinite(x) || !Number.isFinite(y) ||
      !Number.isFinite(width) || !Number.isFinite(height)) {
    return undefined;
  }

  if (x < 0 || y < 0 || width <= 0 || height <= 0) {
    return undefined;
  }

  // Sanity check: values shouldn't be absurdly large
  if (x > 100000 || y > 100000 || width > 100000 || height > 100000) {
    return undefined;
  }

  return { x: Math.round(x), y: Math.round(y), width: Math.round(width), height: Math.round(height) };
}

export async function POST(request: NextRequest) {
  const startTime = Date.now();

  try {
    // Parse form data
    const formData = await request.formData();
    const imageFile = formData.get('image') as File | null;
    const boundingBoxStr = formData.get('boundingBox') as string | null;
    const modelParam = formData.get('model') as string | null;

    // Validate model selection (default to CNN)
    const model: ModelType = (modelParam === 'vit') ? 'vit' : 'cnn';
    const tritonUrl = getInferenceUrl(model);

    if (!imageFile) {
      return NextResponse.json(
        { error: 'No image provided' },
        { status: 400 }
      );
    }

    // Validate file size
    if (imageFile.size > MAX_FILE_SIZE) {
      return NextResponse.json(
        { error: 'Image too large. Maximum size is 10MB.' },
        { status: 400 }
      );
    }

    // Validate file type
    if (!imageFile.type.startsWith('image/')) {
      return NextResponse.json(
        { error: 'Invalid file type. Please upload an image.' },
        { status: 400 }
      );
    }

    // Parse and validate bounding box if provided
    let boundingBox: BoundingBox | undefined;
    if (boundingBoxStr) {
      try {
        const parsed = JSON.parse(boundingBoxStr);
        boundingBox = validateBoundingBox(parsed);
      } catch {
        console.warn('Invalid bounding box JSON, ignoring');
      }
    }

    // Read image buffer
    const imageBuffer = Buffer.from(await imageFile.arrayBuffer());

    // Preprocess image (with optional crop)
    const { tensor, previewBase64 } = await preprocessImage(imageBuffer, boundingBox);

    // Prepare Triton request (ONNX model uses 'input' and 'output' names)
    const tritonRequest = {
      inputs: [
        {
          name: 'input',
          shape: [1, 3, IMAGE_SIZE, IMAGE_SIZE],
          datatype: 'FP32',
          data: Array.from(tensor),
        },
      ],
      outputs: [
        {
          name: 'output',
        },
      ],
    };

    // Call Triton
    const tritonResponse = await fetch(tritonUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(tritonRequest),
    });

    if (!tritonResponse.ok) {
      const errorText = await tritonResponse.text();
      console.error('Triton error:', errorText);
      return NextResponse.json(
        { error: `Model inference failed: ${tritonResponse.status}` },
        { status: 500 }
      );
    }

    const result: TritonResponse = await tritonResponse.json();
    const logits = result.outputs[0].data;

    // Apply softmax to get probabilities
    const probs = softmax(logits);

    // Get top 5 predictions
    const topK = getTopK(probs, 5);

    // Map to class names
    const predictions = topK.map((pred, rank) => ({
      className: CLASS_NAMES[pred.index] || `Class ${pred.index}`,
      confidence: pred.confidence,
      rank: rank + 1,
    }));

    const processingTime = Date.now() - startTime;

    return NextResponse.json({
      predictions,
      processingTime,
      preprocessedImage: previewBase64,
      model: MODEL_ENDPOINTS[model].name,
    });

  } catch (error) {
    console.error('Classification error:', error);
    return NextResponse.json(
      { error: error instanceof Error ? error.message : 'Classification failed' },
      { status: 500 }
    );
  }
}
