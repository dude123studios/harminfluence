#!/usr/bin/env python3
"""
Quick script to verify GPU setup for Lambda Labs.
Run this after setting up the environment to ensure GPU is working.
"""

import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent))

from utils.gpu_config import (
    get_device,
    get_device_map,
    print_gpu_info,
    setup_cuda_environment,
    get_available_memory_gb
)
import torch

def main():
    print("=" * 60)
    print("GPU Verification Script")
    print("=" * 60)
    
    # Setup CUDA environment
    setup_cuda_environment()
    
    # Print GPU info
    print_gpu_info()
    
    # Test basic GPU operations
    if torch.cuda.is_available():
        print("\nTesting GPU operations...")
        
        # Create a test tensor on GPU
        device = get_device()
        test_tensor = torch.randn(1000, 1000).to(device)
        result = torch.matmul(test_tensor, test_tensor)
        
        print(f"✓ Successfully created tensor on {device}")
        print(f"✓ GPU computation successful")
        print(f"✓ Result shape: {result.shape}")
        
        # Test model loading (lightweight)
        print("\nTesting model loading capability...")
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained("gpt2")  # Small model for testing
            print("✓ Tokenizer loading successful")
        except Exception as e:
            print(f"⚠ Tokenizer loading failed: {e}")
        
        print("\n" + "=" * 60)
        print("GPU Setup: ✓ VERIFIED")
        print("=" * 60)
        print("\nYour Lambda Labs instance is ready to run the experiment!")
        print("Next steps:")
        print("  1. python data/load_limo.py")
        print("  2. python experiments/compute_influence.py")
    else:
        print("\n" + "=" * 60)
        print("⚠ WARNING: No GPU detected!")
        print("=" * 60)
        print("\nThe experiment will run on CPU, which will be very slow.")
        print("Please ensure:")
        print("  1. You're using a GPU instance on Lambda Labs")
        print("  2. CUDA drivers are installed: nvidia-smi")
        print("  3. PyTorch with CUDA support is installed")

if __name__ == "__main__":
    main()
