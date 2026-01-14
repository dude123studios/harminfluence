#!/bin/bash
# Setup script for Lambda Labs GPU instances

echo "Setting up environment for Lambda Labs..."

# Check for GPU
if command -v nvidia-smi &> /dev/null; then
    echo "GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "Warning: nvidia-smi not found. GPU may not be available."
fi

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Verify PyTorch CUDA
echo "Verifying PyTorch CUDA installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'GPU count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}')"

# Set environment variables for Lambda Labs
export LAMBDA_LABS=true
export USE_GPU=true
export DEVICE_MAP=auto
export LOAD_IN_4BIT=true

echo "Setup complete!"
echo ""
echo "To run the experiment:"
echo "  python experiments/compute_influence.py"
echo ""
echo "To verify GPU is working:"
echo "  python -c \"from utils.gpu_config import print_gpu_info; print_gpu_info()\""
