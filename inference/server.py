#!/usr/bin/env python3
"""
Local Inference Server for NABirds Classification

A simple Flask server that provides the same API as Triton Inference Server,
allowing the web app to run locally without Kubernetes/Triton infrastructure.

Usage:
    # Start server with EfficientNet-B3 model:
    python server.py --model models/nabirds_classifier.onnx --port 8000

    # Start server with ViT model:
    python server.py --model models/nabirds_classifier_vit.onnx --port 8001

The server exposes a Triton-compatible endpoint at:
    POST /v2/models/<model_name>/infer
"""

import argparse
import json
import signal
from pathlib import Path
from functools import wraps

import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for local development

# Global model session
model_session = None
model_name = None

# Inference timeout in seconds
INFERENCE_TIMEOUT = 30


class InferenceTimeout(Exception):
    """Raised when inference takes too long."""
    pass


def timeout_handler(signum, frame):
    """Signal handler for inference timeout."""
    raise InferenceTimeout("Inference timed out")


def load_model(model_path: str) -> ort.InferenceSession:
    """Load ONNX model."""
    print(f"Loading model from {model_path}...")

    # Use CPU by default, GPU if available
    providers = ['CPUExecutionProvider']
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        print("Using GPU for inference")
    else:
        print("Using CPU for inference")

    session = ort.InferenceSession(model_path, providers=providers)

    # Print model info
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    print(f"Input: {input_info.name}, shape: {input_info.shape}, type: {input_info.type}")
    print(f"Output: {output_info.name}, shape: {output_info.shape}, type: {output_info.type}")

    return session


@app.route('/v2/models/<model>/infer', methods=['POST'])
def infer(model):
    """Triton-compatible inference endpoint."""
    global model_session

    if model_session is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()

        # Parse input tensor from Triton format
        inputs = data.get('inputs', [])
        if not inputs:
            return jsonify({'error': 'No inputs provided'}), 400

        input_data = inputs[0]
        input_name = input_data.get('name', 'input')
        shape = input_data.get('shape', [1, 3, 224, 224])
        tensor_data = input_data.get('data', [])

        # Validate input shape
        expected_shape = [1, 3, 224, 224]
        if len(shape) != 4 or shape[1:] != expected_shape[1:]:
            return jsonify({'error': f'Invalid input shape {shape}. Expected [batch, 3, 224, 224]'}), 400

        # Convert to numpy array
        input_array = np.array(tensor_data, dtype=np.float32).reshape(shape)

        # Run inference with timeout
        output_name = model_session.get_outputs()[0].name
        actual_input_name = model_session.get_inputs()[0].name

        # Set up timeout (Unix only - on Windows this is a no-op)
        old_handler = None
        try:
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(INFERENCE_TIMEOUT)
        except (AttributeError, ValueError):
            # SIGALRM not available (Windows) or signal handling not allowed
            pass

        try:
            outputs = model_session.run([output_name], {actual_input_name: input_array})
        finally:
            # Cancel the alarm
            try:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)
            except (AttributeError, ValueError):
                pass

        logits = outputs[0]

        # Return in Triton format
        response = {
            'outputs': [{
                'name': 'output',
                'shape': list(logits.shape),
                'datatype': 'FP32',
                'data': logits.flatten().tolist()
            }]
        }

        return jsonify(response)

    except InferenceTimeout:
        print("Inference timed out")
        return jsonify({'error': 'Inference timed out'}), 504
    except Exception as e:
        print(f"Inference error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/v2/health/ready', methods=['GET'])
def health_ready():
    """Health check endpoint."""
    if model_session is not None:
        return jsonify({'status': 'ready'})
    return jsonify({'status': 'not ready'}), 503


@app.route('/v2/health/live', methods=['GET'])
def health_live():
    """Liveness check endpoint."""
    return jsonify({'status': 'live'})


@app.route('/', methods=['GET'])
def index():
    """Root endpoint with usage info."""
    return jsonify({
        'service': 'NABirds Local Inference Server',
        'model': model_name,
        'endpoints': {
            'inference': f'POST /v2/models/{model_name}/infer',
            'health': 'GET /v2/health/ready'
        }
    })


def main():
    global model_session, model_name

    parser = argparse.ArgumentParser(description='Local Inference Server for NABirds')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to ONNX model file')
    parser.add_argument('--port', type=int, default=8000,
                       help='Port to run server on (default: 8000)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')

    args = parser.parse_args()

    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path}")
        print("\nTo get the model, either:")
        print("  1. Train it yourself using the training notebooks/scripts")
        print("  2. Download pre-trained models (see models/README.md)")
        return

    model_session = load_model(str(model_path))
    model_name = model_path.stem  # Use filename without extension as model name

    print(f"\nServer ready!")
    print(f"  - Inference endpoint: http://{args.host}:{args.port}/v2/models/{model_name}/infer")
    print(f"  - Health check: http://{args.host}:{args.port}/v2/health/ready")
    print(f"\nPress Ctrl+C to stop.\n")

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == '__main__':
    main()
