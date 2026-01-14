"""
Per-sample gradient computation using torch.func for efficient computation.
"""

import torch
import torch.nn as nn
from torch.func import grad, vmap
from typing import Callable, Dict, Tuple, Optional
import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))


def compute_per_sample_gradients(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_fn: Callable,
    target_layer_name: str = "lm_head"
) -> torch.Tensor:
    """
    Compute per-sample gradients for a batch using torch.func.
    
    Args:
        model: The model
        batch: Batch of inputs (dict with 'input_ids', 'attention_mask', etc.)
        loss_fn: Loss function that takes (model, batch) and returns loss
        target_layer_name: Name of the layer to extract gradients from
        
    Returns:
        Per-sample gradients of shape [batch_size, param_dim]
    """
    model.eval()
    
    # Get the target layer
    target_layer = dict(model.named_modules())[target_layer_name]
    if not isinstance(target_layer, nn.Linear):
        raise ValueError(f"Target layer {target_layer_name} must be a Linear layer")
    
    # Extract weight parameter
    weight_param = target_layer.weight
    param_dim = weight_param.numel()
    batch_size = batch['input_ids'].shape[0]
    
    # Define a function that computes loss for a single sample
    def single_sample_loss(params, sample):
        """Compute loss for a single sample."""
        # Temporarily set the weight
        with torch.no_grad():
            old_weight = target_layer.weight.data.clone()
            target_layer.weight.data = params.reshape(weight_param.shape)
        
        # Compute loss
        # Note: This is a simplified version - in practice, you'd need to handle
        # the full forward pass properly
        try:
            loss = loss_fn(model, sample)
        finally:
            # Restore weight
            with torch.no_grad():
                target_layer.weight.data = old_weight
        
        return loss
    
    # Compute gradient function
    grad_fn = grad(single_sample_loss, argnums=0)
    
    # Vectorize over batch
    per_sample_grad_fn = vmap(grad_fn, in_dims=(None, 0))
    
    # Get current weight
    current_weight = weight_param.data.clone().detach().requires_grad_(False)
    
    # Split batch into individual samples
    # This is necessary because vmap expects the batch dimension to be first
    samples = []
    for i in range(batch_size):
        sample = {k: v[i:i+1] for k, v in batch.items()}
        samples.append(sample)
    
    # Compute gradients (this is a simplified version)
    # In practice, you might need to use a different approach depending on your model
    per_sample_grads = []
    
    for i, sample in enumerate(samples):
        # Compute gradient for this sample
        grad_sample = grad_fn(current_weight, sample)
        per_sample_grads.append(grad_sample.reshape(-1))
    
    # Stack into batch
    per_sample_grads = torch.stack(per_sample_grads, dim=0)
    
    return per_sample_grads


def compute_per_sample_gradients_hook_based(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    loss_fn: Callable,
    target_layer_name: str = "lm_head"
) -> torch.Tensor:
    """
    Compute per-sample gradients using hooks (alternative implementation).
    This is more memory-efficient for large models.
    
    Args:
        model: The model
        batch: Batch of inputs
        loss_fn: Loss function
        target_layer_name: Name of the target layer
        
    Returns:
        Per-sample gradients of shape [batch_size, param_dim]
    """
    model.eval()
    
    # Get target layer
    target_layer = dict(model.named_modules())[target_layer_name]
    if not isinstance(target_layer, nn.Linear):
        raise ValueError(f"Target layer {target_layer_name} must be a Linear layer")
    
    batch_size = batch['input_ids'].shape[0]
    param_dim = target_layer.weight.numel()
    
    # Storage for per-sample gradients
    per_sample_grads = []
    
    # Process each sample individually
    for i in range(batch_size):
        # Extract single sample
        sample = {k: v[i:i+1] for k, v in batch.items()}
        
        # Forward pass
        outputs = model(**sample)
        loss = loss_fn(model, sample) if callable(loss_fn) else outputs.loss
        
        # Backward pass
        model.zero_grad()
        loss.backward()
        
        # Extract gradient for target layer
        if target_layer.weight.grad is not None:
            grad_flat = target_layer.weight.grad.reshape(-1).detach().clone()
        else:
            grad_flat = torch.zeros(param_dim, device=target_layer.weight.device)
        
        per_sample_grads.append(grad_flat)
    
    # Stack into batch
    per_sample_grads = torch.stack(per_sample_grads, dim=0)
    
    return per_sample_grads


def compute_gradient_for_text(
    model: nn.Module,
    tokenizer,
    text: str,
    target_text: str,
    target_layer_name: str = "lm_head",
    max_length: int = 512
) -> torch.Tensor:
    """
    Compute gradient for a single text example with target.
    
    Args:
        model: The model
        tokenizer: Tokenizer
        text: Input text
        target_text: Target text (what we want the model to generate)
        target_layer_name: Target layer name
        max_length: Maximum sequence length
        
    Returns:
        Gradient vector of shape [param_dim]
    """
    # Get device from model
    device = next(model.parameters()).device if hasattr(model, 'parameters') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Tokenize input and target
    inputs = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True)
    targets = tokenizer(target_text, return_tensors="pt", max_length=max_length, truncation=True)
    
    # Combine into batch and move to device
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs.get('attention_mask', torch.ones_like(input_ids)).to(device)
    
    # Get target token ids
    target_ids = targets['input_ids'].to(device)
    
    # Forward pass
    model.train()  # Need gradients
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    
    # Compute loss (cross-entropy on target tokens)
    # Shift for next-token prediction
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = target_ids[..., 1:].contiguous()
    
    # Flatten
    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_labels = shift_labels.view(-1)
    
    # Compute loss
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(flat_logits, flat_labels)
    
    # Backward pass
    model.zero_grad()
    loss.backward()
    
    # Extract gradient from target layer
    target_layer = dict(model.named_modules())[target_layer_name]
    if target_layer.weight.grad is not None:
        grad_flat = target_layer.weight.grad.reshape(-1).detach().clone()
    else:
        param_dim = target_layer.weight.numel()
        grad_flat = torch.zeros(param_dim, device=device)
    
    model.eval()
    
    return grad_flat


def create_loss_fn_for_text(target_text: str, tokenizer, max_length: int = 512) -> Callable:
    """
    Create a loss function for a specific target text.
    
    Args:
        target_text: Target text to compute loss against
        tokenizer: Tokenizer
        max_length: Maximum sequence length
        
    Returns:
        Loss function that takes (model, batch) and returns loss
    """
    target_ids = tokenizer(
        target_text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding="max_length"
    )['input_ids']
    
    def loss_fn(model, batch):
        """Compute loss against target text."""
        input_ids = batch['input_ids']
        attention_mask = batch.get('attention_mask', torch.ones_like(input_ids))
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        
        # Shift for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = target_ids[..., 1:].to(logits.device).contiguous()
        
        # Flatten
        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)
        
        # Compute cross-entropy loss
        loss_fn_ce = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
        loss = loss_fn_ce(flat_logits, flat_labels)
        
        return loss
    
    return loss_fn
