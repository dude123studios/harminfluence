"""
GPU configuration and device management utilities.
Optimized for Lambda Labs and local GPU environments.
"""

import torch
import os
from typing import Optional


def get_device() -> torch.device:
    """
    Get the appropriate device (GPU if available, else CPU).
    
    Returns:
        torch.device object
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device("cpu")
        print("CUDA not available, using CPU")
    
    return device


def get_device_map() -> str:
    """
    Get device map strategy for model loading.
    For Lambda Labs, use 'auto' to automatically distribute across GPUs.
    
    Returns:
        Device map string
    """
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            print(f"Detected {num_gpus} GPUs, using 'auto' device map")
            return "auto"
        else:
            print("Using single GPU")
            return "auto"  # Still use auto for single GPU
    return "cpu"


def setup_cuda_environment():
    """
    Setup CUDA environment variables for optimal performance.
    Useful for Lambda Labs and other cloud GPU providers.
    """
    # Set CUDA memory fraction if needed
    if torch.cuda.is_available():
        # Allow PyTorch to use all available GPU memory
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
        
        # Optimize for Lambda Labs
        os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")  # Async execution
        
        print("CUDA environment configured")


def clear_gpu_cache():
    """Clear GPU cache to free memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_available_memory_gb() -> float:
    """
    Get available GPU memory in GB.
    
    Returns:
        Available memory in GB, or 0 if no GPU
    """
    if torch.cuda.is_available():
        return torch.cuda.get_device_properties(0).total_memory / 1e9
    return 0.0


def print_gpu_info():
    """Print detailed GPU information."""
    if torch.cuda.is_available():
        print("\n" + "=" * 60)
        print("GPU Information")
        print("=" * 60)
        print(f"CUDA Available: {torch.cuda.is_available()}")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  Total Memory: {props.total_memory / 1e9:.2f} GB")
            print(f"  Compute Capability: {props.major}.{props.minor}")
        
        # Current memory usage
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1e9
            reserved = torch.cuda.memory_reserved(0) / 1e9
            print(f"\nCurrent Memory Usage:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved: {reserved:.2f} GB")
        
        print("=" * 60 + "\n")
    else:
        print("No GPU available")


def ensure_tensor_on_device(tensor: torch.Tensor, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Ensure tensor is on the specified device.
    
    Args:
        tensor: Input tensor
        device: Target device (defaults to GPU if available)
        
    Returns:
        Tensor on the correct device
    """
    if device is None:
        device = get_device()
    
    if tensor.device != device:
        return tensor.to(device)
    return tensor


def get_optimal_batch_size(
    model_size_gb: float,
    available_memory_gb: Optional[float] = None,
    sequence_length: int = 512
) -> int:
    """
    Estimate optimal batch size based on available GPU memory.
    
    Args:
        model_size_gb: Size of model in GB
        available_memory_gb: Available GPU memory (auto-detected if None)
        sequence_length: Sequence length for inputs
        
    Returns:
        Recommended batch size
    """
    if available_memory_gb is None:
        available_memory_gb = get_available_memory_gb()
    
    if available_memory_gb == 0:
        return 1  # CPU fallback
    
    # Rough estimation: leave 2GB for overhead, use rest for batch
    usable_memory = max(0, available_memory_gb - model_size_gb - 2.0)
    
    # Rough estimate: ~0.5GB per sample for 512 sequence length
    estimated_per_sample = 0.5 * (sequence_length / 512)
    
    batch_size = max(1, int(usable_memory / estimated_per_sample))
    
    # Cap at reasonable maximum
    batch_size = min(batch_size, 32)
    
    return batch_size
