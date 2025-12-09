#!/bin/bash
set -e

echo "=== FLUX.2-dev Setup ==="

# Check for NVIDIA GPU
echo "Checking for GPU..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found. Is this a GPU instance?"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
echo ""

# Install UV if not present
if ! command -v uv &> /dev/null; then
    echo "Installing UV..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
fi

# Navigate to server directory
cd "$(dirname "$0")/../server"

# Sync dependencies from pyproject.toml
echo "Installing Python dependencies with UV..."
uv sync

# Install diffusers from git (required for FLUX.2 support)
echo "Installing diffusers from git..."
uv add git+https://github.com/huggingface/diffusers

# Verify CUDA is available in torch
echo ""
echo "Verifying PyTorch CUDA support..."
uv run python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU only!\"}')"

CUDA_OK=$(uv run python -c "import torch; print(torch.cuda.is_available())")
if [ "$CUDA_OK" != "True" ]; then
    echo ""
    echo "ERROR: PyTorch cannot see CUDA!"
    echo "Installing PyTorch with CUDA support..."
    uv add torch --index-url https://download.pytorch.org/whl/cu124 --reinstall
fi

# Login to Hugging Face (required for model access)
echo ""
echo "=== Hugging Face Login ==="
echo "You need to login to Hugging Face to download FLUX.2-dev"
echo "Get your token at: https://huggingface.co/settings/tokens"
echo ""
uv run huggingface-cli login

echo ""
echo "=== Setup Complete ==="
echo "Run: cd server && uv run python generate.py \"your prompt\""
