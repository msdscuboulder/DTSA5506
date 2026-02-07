#!/bin/bash
#
# NABirds Classification Project - Setup and Run Script
#
# This script guides you through the complete workflow:
#   1. Environment setup (Python venv, Node.js)
#   2. Data download and preprocessing
#   3. Model training
#   4. Starting inference server and web app
#
# Usage:
#   ./run.sh setup      # Set up Python and Node environments
#   ./run.sh download   # Download NABirds dataset
#   ./run.sh preprocess # Preprocess raw data
#   ./run.sh train      # Train a model
#   ./run.sh serve      # Start inference server + web app
#   ./run.sh all        # Run complete pipeline (interactive)
#
# Or run interactively:
#   ./run.sh
#

set -e

# =============================================================================
# Configuration
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/venv"
DATA_RAW_DIR="${SCRIPT_DIR}/data/raw"
DATA_PROCESSED_DIR="${SCRIPT_DIR}/data/processed"
MODELS_DIR="${SCRIPT_DIR}/models"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# =============================================================================
# Helper Functions
# =============================================================================

print_header() {
    echo ""
    echo -e "${BLUE}============================================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}============================================================${NC}"
    echo ""
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${BLUE}→ $1${NC}"
}

check_command() {
    if command -v "$1" &> /dev/null; then
        return 0
    else
        return 1
    fi
}

activate_venv() {
    if [ -f "${VENV_DIR}/bin/activate" ]; then
        source "${VENV_DIR}/bin/activate"
        return 0
    else
        print_error "Virtual environment not found. Run './run.sh setup' first."
        return 1
    fi
}

load_nvm() {
    # Load nvm if available
    NVM_DIR="${HOME}/.nvm"
    if [ -s "${NVM_DIR}/nvm.sh" ]; then
        export NVM_DIR="${NVM_DIR}"
        \. "${NVM_DIR}/nvm.sh"
        return 0
    else
        print_error "nvm not found. Run './run.sh setup' first."
        return 1
    fi
}

# =============================================================================
# Setup Functions
# =============================================================================

setup_python() {
    print_header "Setting up Python Environment"

    # Check Python version
    if ! check_command python3; then
        print_error "Python 3 not found. Please install Python 3.9 or later."
        exit 1
    fi

    PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    print_info "Found Python ${PYTHON_VERSION}"

    # Create virtual environment
    if [ ! -d "${VENV_DIR}" ]; then
        print_info "Creating virtual environment..."
        python3 -m venv "${VENV_DIR}"
        print_success "Virtual environment created at ${VENV_DIR}"
    else
        print_info "Virtual environment already exists"
    fi

    # Activate and install dependencies
    source "${VENV_DIR}/bin/activate"

    print_info "Upgrading pip..."
    pip install --upgrade pip > /dev/null

    print_info "Installing Python dependencies..."
    pip install -r "${SCRIPT_DIR}/requirements.txt"

    print_success "Python environment ready"
    echo ""
    echo "To activate manually:"
    echo "  source ${VENV_DIR}/bin/activate"
}

install_node() {
    # Install Node.js using nvm
    print_info "Installing Node.js via nvm..."

    NVM_DIR="${HOME}/.nvm"

    # Install nvm if not present
    if [ ! -d "${NVM_DIR}" ]; then
        print_info "Installing nvm..."
        curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
    fi

    # Load nvm
    export NVM_DIR="${NVM_DIR}"
    [ -s "${NVM_DIR}/nvm.sh" ] && \. "${NVM_DIR}/nvm.sh"

    # Install Node.js 20 LTS (required for Next.js 16+)
    print_info "Installing Node.js 20 LTS..."
    nvm install 20
    nvm use 20

    print_success "Node.js installed successfully"
}

setup_node() {
    print_header "Setting up Node.js Environment"

    NVM_DIR="${HOME}/.nvm"

    # Load nvm if it exists
    if [ -s "${NVM_DIR}/nvm.sh" ]; then
        print_info "Loading nvm..."
        export NVM_DIR="${NVM_DIR}"
        \. "${NVM_DIR}/nvm.sh"
    fi

    # Check Node.js, install if not found
    if ! check_command node; then
        print_warning "Node.js not found. Installing automatically..."
        install_node
    fi

    # Check Node.js version (need >= 20 for Next.js 16)
    NODE_VERSION=$(node --version)
    NODE_MAJOR=$(echo "${NODE_VERSION}" | sed 's/v\([0-9]*\).*/\1/')

    if [ "${NODE_MAJOR}" -lt 20 ]; then
        print_warning "Node.js ${NODE_VERSION} is too old. Next.js 16 requires Node.js 20+."
        print_info "Upgrading Node.js..."
        install_node
        NODE_VERSION=$(node --version)
    fi

    print_info "Found Node.js ${NODE_VERSION}"

    # Check npm
    if ! check_command npm; then
        print_error "npm not found. Node.js installation may have failed."
        exit 1
    fi

    # Install webapp dependencies
    print_info "Installing webapp dependencies..."
    cd "${SCRIPT_DIR}/webapp"
    npm install
    cd "${SCRIPT_DIR}"

    print_success "Node.js environment ready"
}

setup_all() {
    setup_python
    setup_node
    print_header "Setup Complete"
    print_success "All dependencies installed!"
    echo ""
    echo "To use node/npm directly in your shell, run:"
    echo "  source ~/.nvm/nvm.sh"
    echo ""
    echo "Next steps:"
    echo "  1. Download data:   ./run.sh download"
    echo "  2. Preprocess:      ./run.sh preprocess"
    echo "  3. Train:           ./run.sh train"
    echo "  4. Run app:         ./run.sh serve"
}

# =============================================================================
# Data Functions
# =============================================================================

download_data() {
    local URL="${1:-}"

    print_header "Download NABirds Dataset"

    activate_venv || exit 1

    mkdir -p "${DATA_RAW_DIR}"

    # Check if data already extracted
    if [ -f "${DATA_RAW_DIR}/images.txt" ] || [ -d "${DATA_RAW_DIR}/nabirds" ]; then
        print_warning "Dataset appears to already exist at ${DATA_RAW_DIR}"
        read -p "Re-download? (y/N): " confirm
        if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
            print_info "Skipping download"
            return 0
        fi
    fi

    # If URL provided, download it
    if [ -n "${URL}" ]; then
        print_info "Downloading from URL..."
        python "${SCRIPT_DIR}/scripts/download_data.py" --url "${URL}" --output-dir "${DATA_RAW_DIR}"
        return $?
    fi

    # Check if archive already exists and extract it
    ARCHIVE_FILE=""
    for f in "${DATA_RAW_DIR}/archive.zip" "${DATA_RAW_DIR}/nabirds.zip" "${DATA_RAW_DIR}/nabirds.tar.gz" "${DATA_RAW_DIR}/nabirds.tar"; do
        if [ -f "$f" ]; then
            ARCHIVE_FILE="$f"
            break
        fi
    done

    if [ -n "${ARCHIVE_FILE}" ]; then
        print_info "Found archive: ${ARCHIVE_FILE}"
        print_info "Extracting..."
        python "${SCRIPT_DIR}/scripts/download_data.py" --archive "${ARCHIVE_FILE}" --output-dir "${DATA_RAW_DIR}" --keep-archive
    else
        # No archive found - show download instructions
        python "${SCRIPT_DIR}/scripts/download_data.py" --output-dir "${DATA_RAW_DIR}"
    fi
}

preprocess_data() {
    print_header "Preprocess Dataset"

    activate_venv || exit 1

    # Find the raw data directory
    RAW_DIR="${DATA_RAW_DIR}"
    if [ -d "${DATA_RAW_DIR}/nabirds" ]; then
        RAW_DIR="${DATA_RAW_DIR}/nabirds"
    fi

    if [ ! -f "${RAW_DIR}/images.txt" ]; then
        print_error "Raw dataset not found at ${RAW_DIR}"
        print_info "Run './run.sh download' first"
        exit 1
    fi

    print_info "Input: ${RAW_DIR}"
    print_info "Output: ${DATA_PROCESSED_DIR}"

    mkdir -p "${DATA_PROCESSED_DIR}"

    python "${SCRIPT_DIR}/training/nabirds-data-prep.py" \
        --data-dir "${RAW_DIR}" \
        --output-dir "${DATA_PROCESSED_DIR}"

    print_success "Data preprocessing complete"
    echo ""
    echo "Processed data saved to: ${DATA_PROCESSED_DIR}"
}

# =============================================================================
# Training Functions
# =============================================================================

train_model() {
    print_header "Train Model"

    activate_venv || exit 1

    # Check for processed data
    if [ ! -d "${DATA_PROCESSED_DIR}/train" ]; then
        print_error "Processed data not found at ${DATA_PROCESSED_DIR}"
        print_info "Run './run.sh preprocess' first"
        exit 1
    fi

    # Model selection
    echo "Select model to train:"
    echo "  1) EfficientNet-B3 (CNN) - faster, ~76% accuracy"
    echo "  2) ViT-B/16 (Transformer) - slower, ~85% accuracy"
    echo ""
    read -p "Choice [1/2]: " model_choice

    case "$model_choice" in
        1)
            MODEL="efficientnet_b3"
            ;;
        2)
            MODEL="vit_b_16"
            ;;
        *)
            print_error "Invalid choice"
            exit 1
            ;;
    esac

    mkdir -p "${MODELS_DIR}"

    print_info "Training ${MODEL}..."
    echo ""

    python "${SCRIPT_DIR}/training/train_local.py" \
        --model "${MODEL}" \
        --data-dir "${DATA_PROCESSED_DIR}" \
        --output-dir "${MODELS_DIR}"

    print_success "Training complete"
    echo ""
    echo "Model saved to: ${MODELS_DIR}"
    echo ""
    echo "Next: Run './run.sh serve' to start the web app"
}

# =============================================================================
# Serve Functions
# =============================================================================

serve() {
    print_header "Start Inference Server and Web App"

    # Check for ONNX models
    CNN_MODEL="${MODELS_DIR}/nabirds_classifier.onnx"
    VIT_MODEL="${MODELS_DIR}/nabirds_classifier_vit.onnx"

    HAS_CNN=false
    HAS_VIT=false

    if [ -f "${CNN_MODEL}" ]; then
        HAS_CNN=true
        print_success "Found CNN model: ${CNN_MODEL}"
    fi

    if [ -f "${VIT_MODEL}" ]; then
        HAS_VIT=true
        print_success "Found ViT model: ${VIT_MODEL}"
    fi

    if [ "$HAS_CNN" = false ] && [ "$HAS_VIT" = false ]; then
        print_error "No ONNX models found in ${MODELS_DIR}"
        echo ""
        echo "After training, export your model to ONNX:"
        echo "  - Run the export cell in the Jupyter notebook, or"
        echo "  - See README.md for manual export instructions"
        echo ""
        echo "Expected files:"
        echo "  - ${CNN_MODEL}"
        echo "  - ${VIT_MODEL}"
        exit 1
    fi

    activate_venv || exit 1
    load_nvm || exit 1

    # Create webapp .env.local
    print_info "Configuring webapp..."
    ENV_FILE="${SCRIPT_DIR}/webapp/.env.local"
    echo "# Auto-generated by run.sh" > "${ENV_FILE}"

    if [ "$HAS_CNN" = true ]; then
        echo "INFERENCE_URL_CNN=http://localhost:8000/v2/models/nabirds_classifier/infer" >> "${ENV_FILE}"
    fi

    if [ "$HAS_VIT" = true ]; then
        echo "INFERENCE_URL_VIT=http://localhost:8001/v2/models/nabirds_classifier_vit/infer" >> "${ENV_FILE}"
    fi

    # Start inference servers in background
    print_info "Starting inference server(s)..."

    if [ "$HAS_CNN" = true ]; then
        python "${SCRIPT_DIR}/inference/server.py" \
            --model "${CNN_MODEL}" \
            --port 8000 &
        CNN_PID=$!
        print_success "CNN inference server started (PID: ${CNN_PID}, port 8000)"
    fi

    if [ "$HAS_VIT" = true ]; then
        python "${SCRIPT_DIR}/inference/server.py" \
            --model "${VIT_MODEL}" \
            --port 8001 &
        VIT_PID=$!
        print_success "ViT inference server started (PID: ${VIT_PID}, port 8001)"
    fi

    # Give servers time to start
    sleep 3

    # Start webapp
    print_info "Starting web application..."
    cd "${SCRIPT_DIR}/webapp"

    echo ""
    echo -e "${GREEN}============================================================${NC}"
    echo -e "${GREEN}  Application Ready!${NC}"
    echo -e "${GREEN}============================================================${NC}"
    echo ""
    echo "  Web App:      http://localhost:3000"
    if [ "$HAS_CNN" = true ]; then
        echo "  CNN Server:   http://localhost:8000"
    fi
    if [ "$HAS_VIT" = true ]; then
        echo "  ViT Server:   http://localhost:8001"
    fi
    echo ""
    echo "  Press Ctrl+C to stop all services"
    echo ""

    # Trap to clean up background processes
    trap "echo ''; echo 'Stopping services...'; kill ${CNN_PID:-0} ${VIT_PID:-0} 2>/dev/null; exit 0" INT TERM

    # Start webapp (foreground)
    npm run dev

    # Clean up if webapp exits
    kill ${CNN_PID:-0} ${VIT_PID:-0} 2>/dev/null
}

# =============================================================================
# Interactive Menu
# =============================================================================

show_menu() {
    print_header "NABirds Classification Project"

    echo "What would you like to do?"
    echo ""
    echo "  1) Setup environment (Python venv + Node.js)"
    echo "  2) Download NABirds dataset"
    echo "  3) Preprocess data"
    echo "  4) Train model"
    echo "  5) Start inference server + web app"
    echo "  6) Run complete pipeline"
    echo "  7) Exit"
    echo ""
    read -p "Choice [1-7]: " choice

    case "$choice" in
        1) setup_all ;;
        2) download_data ;;
        3) preprocess_data ;;
        4) train_model ;;
        5) serve ;;
        6)
            setup_all
            download_data
            preprocess_data
            train_model
            serve
            ;;
        7) exit 0 ;;
        *) print_error "Invalid choice"; show_menu ;;
    esac
}

# =============================================================================
# Main
# =============================================================================

case "${1:-}" in
    setup)
        setup_all
        ;;
    download)
        download_data "${2:-}"
        ;;
    preprocess)
        preprocess_data
        ;;
    train)
        train_model
        ;;
    serve)
        serve
        ;;
    all)
        setup_all
        download_data
        preprocess_data
        train_model
        serve
        ;;
    help|--help|-h)
        echo "Usage: $0 [command] [options]"
        echo ""
        echo "Commands:"
        echo "  setup              Set up Python and Node environments"
        echo "  download [URL]     Download/extract NABirds dataset"
        echo "                     - With URL: downloads from that URL"
        echo "                     - Without URL: extracts data/raw/archive.zip if present"
        echo "                     - Otherwise: prints instructions for getting access"
        echo "  preprocess         Preprocess raw data"
        echo "  train              Train a model"
        echo "  serve              Start inference server + web app"
        echo "  all                Run complete pipeline"
        echo ""
        echo "Run without arguments for interactive menu."
        ;;
    "")
        show_menu
        ;;
    *)
        print_error "Unknown command: $1"
        echo "Run '$0 help' for usage."
        exit 1
        ;;
esac
