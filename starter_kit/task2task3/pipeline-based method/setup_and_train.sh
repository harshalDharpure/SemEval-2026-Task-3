#!/bin/bash

# Setup and Training script for SemEval-2026 Task 3 Track A
# This script installs dependencies and starts training

set -e  # Exit on error

# Set GPU
export CUDA_VISIBLE_DEVICES=0

# Base paths
BASE_DIR="/home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026"
STARTER_KIT_DIR="${BASE_DIR}/starter_kit/task2task3/pipeline-based method"
cd "${STARTER_KIT_DIR}"

echo "=========================================="
echo "Setting up environment for Track A training"
echo "=========================================="

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Check if PyTorch is installed
if ! python -c "import torch" 2>/dev/null; then
    echo "PyTorch not found. Installing dependencies..."
    echo "This may take a few minutes..."
    pip install --upgrade pip
    pip install torch transformers numpy 2>&1 | tail -20
    echo "Installation complete!"
else
    echo "PyTorch is already installed."
fi

# Verify installation
echo ""
echo "Verifying installation..."
python -c "import torch; import transformers; print('✓ PyTorch:', torch.__version__); print('✓ Transformers:', transformers.__version__); print('✓ CUDA available:', torch.cuda.is_available()); print('✓ CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo ""
echo "=========================================="
echo "Starting training..."
echo "=========================================="

# Run training script
bash train_track_a_gpu0.sh
