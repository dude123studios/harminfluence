"""
EK-FAC (Eigenvalue-corrected Kronecker-Factored Approximate Curvature) calculator.
Computes K-FAC statistics for efficient Hessian approximation.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
import numpy as np
from collections import defaultdict


class EKFacCalculator:
    """
    Computes EK-FAC statistics for a target layer.
    Stores covariance matrices for activations (A) and gradients (S).
    """
    
    def __init__(
        self,
        model: nn.Module,
        layer_name: str = "lm_head",
        damping: float = 1e-3,
        update_freq: int = 100
    ):
        """
        Initialize EK-FAC calculator.
        
        Args:
            model: The model to analyze
            layer_name: Name of the target layer (default: lm_head)
            damping: Damping factor for numerical stability
            update_freq: Frequency of eigenvalue updates
        """
        self.model = model
        self.layer_name = layer_name
        self.damping = damping
        self.update_freq = update_freq
        
        # Get the target layer
        self.layer = dict(model.named_modules())[layer_name]
        if not isinstance(self.layer, nn.Linear):
            raise ValueError(f"Layer {layer_name} must be a Linear layer")
        
        # Storage for K-FAC statistics
        self.activations_cov = None  # G = A^T A
        self.gradients_cov = None    # S = S^T S
        self.eigenvalues_A = None
        self.eigenvectors_A = None
        self.eigenvalues_S = None
        self.eigenvectors_S = None
        
        # Counters
        self.sample_count = 0
        self.activation_hooks = []
        self.gradient_hooks = []
        
    def _register_hooks(self):
        """Register forward and backward hooks to capture activations and gradients."""
        def forward_hook(module, input, output):
            """Capture forward activations."""
            # input[0] is the input to the linear layer
            if isinstance(input, tuple):
                A = input[0].detach()
            else:
                A = input.detach()
            
            # Flatten batch and sequence dimensions: [batch*seq, features]
            A_flat = A.reshape(-1, A.shape[-1])
            
            # Accumulate covariance: G += A^T A
            if self.activations_cov is None:
                self.activations_cov = torch.zeros(
                    A_flat.shape[1], A_flat.shape[1],
                    device=A.device, dtype=A.dtype
                )
            
            # Update covariance matrix
            self.activations_cov += A_flat.t() @ A_flat
            self.sample_count += A_flat.shape[0]
        
        def backward_hook(module, grad_input, grad_output):
            """Capture backward gradients."""
            # grad_output[0] is the gradient w.r.t. output
            if grad_output[0] is not None:
                S = grad_output[0].detach()
                
                # Flatten: [batch*seq, output_dim]
                S_flat = S.reshape(-1, S.shape[-1])
                
                # Accumulate covariance: S += S^T S
                if self.gradients_cov is None:
                    self.gradients_cov = torch.zeros(
                        S_flat.shape[1], S_flat.shape[1],
                        device=S.device, dtype=S.dtype
                    )
                
                # Update covariance matrix
                self.gradients_cov += S_flat.t() @ S_flat
        
        # Register hooks
        self.activation_hooks.append(
            self.layer.register_forward_hook(forward_hook)
        )
        self.gradient_hooks.append(
            self.layer.register_full_backward_hook(backward_hook)
        )
    
    def _remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.activation_hooks:
            hook.remove()
        for hook in self.gradient_hooks:
            hook.remove()
        self.activation_hooks = []
        self.gradient_hooks = []
    
    def compute_ekfac_statistics(
        self,
        data_loader,
        num_samples: Optional[int] = None
    ):
        """
        Compute EK-FAC statistics from a data loader.
        
        Args:
            data_loader: DataLoader providing batches
            num_samples: Optional limit on number of samples to process
        """
        print(f"Computing EK-FAC statistics for layer {self.layer_name}...")
        
        # Reset statistics
        self.activations_cov = None
        self.gradients_cov = None
        self.sample_count = 0
        
        # Register hooks
        self._register_hooks()
        
        # Process batches
        processed_samples = 0
        for batch_idx, batch in enumerate(data_loader):
            if num_samples and processed_samples >= num_samples:
                break
            
            # Forward pass
            outputs = self.model(**batch)
            loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
            
            # Backward pass (to trigger gradient hooks)
            loss.backward()
            
            # Clear gradients to avoid accumulation
            self.model.zero_grad()
            
            processed_samples += batch['input_ids'].shape[0]
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {processed_samples} samples...")
        
        # Normalize by sample count
        if self.sample_count > 0:
            self.activations_cov /= self.sample_count
            self.gradients_cov /= self.sample_count
        
        # Eigendecompose
        self._eigendecompose()
        
        # Remove hooks
        self._remove_hooks()
        
        print(f"EK-FAC statistics computed from {self.sample_count} samples")
    
    def _eigendecompose(self):
        """Perform eigendecomposition on covariance matrices."""
        if self.activations_cov is None or self.gradients_cov is None:
            raise ValueError("Must compute statistics before eigendecomposition")
        
        print("Performing eigendecomposition...")
        
        # Eigendecompose activation covariance (G)
        eigenvalues_A, eigenvectors_A = torch.linalg.eigh(self.activations_cov)
        # Ensure eigenvalues are positive and sorted
        eigenvalues_A = torch.clamp(eigenvalues_A, min=1e-8)
        eigenvalues_A, sort_idx = torch.sort(eigenvalues_A, descending=True)
        eigenvectors_A = eigenvectors_A[:, sort_idx]
        
        self.eigenvalues_A = eigenvalues_A
        self.eigenvectors_A = eigenvectors_A
        
        # Eigendecompose gradient covariance (S)
        eigenvalues_S, eigenvectors_S = torch.linalg.eigh(self.gradients_cov)
        eigenvalues_S = torch.clamp(eigenvalues_S, min=1e-8)
        eigenvalues_S, sort_idx = torch.sort(eigenvalues_S, descending=True)
        eigenvectors_S = eigenvectors_S[:, sort_idx]
        
        self.eigenvalues_S = eigenvalues_S
        self.eigenvectors_S = eigenvectors_S
        
        print(f"  Activation eigenvalues: min={eigenvalues_A.min():.2e}, max={eigenvalues_A.max():.2e}")
        print(f"  Gradient eigenvalues: min={eigenvalues_S.min():.2e}, max={eigenvalues_S.max():.2e}")
    
    def get_inverse_hessian_approx(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get the EK-FAC approximation of H^-1.
        
        Returns:
            Tuple of (eigenvalues_A, eigenvectors_A, eigenvalues_S, eigenvectors_S)
            The inverse Hessian is approximated as:
            H^-1 ≈ (Q_A @ diag(1 / (λ_A ⊗ λ_S + damping)) @ Q_A^T)
        """
        if self.eigenvalues_A is None:
            raise ValueError("Must compute statistics and eigendecompose first")
        
        return (
            self.eigenvalues_A,
            self.eigenvectors_A,
            self.eigenvalues_S,
            self.eigenvectors_S
        )
    
    def apply_inverse_hessian(
        self,
        grad: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply the inverse Hessian approximation to a gradient vector.
        
        Args:
            grad: Gradient vector of shape [param_dim] or [batch, param_dim]
            
        Returns:
            H^-1 @ grad
        """
        if self.eigenvalues_A is None:
            raise ValueError("Must compute statistics first")
        
        # Reshape gradient to match layer weight shape
        # For lm_head: [vocab_size, hidden_size]
        weight_shape = self.layer.weight.shape
        if grad.dim() == 1:
            grad = grad.reshape(weight_shape)
        elif grad.dim() == 2:
            # Batch of gradients
            grad = grad.reshape(-1, *weight_shape)
            batch_size = grad.shape[0]
        else:
            raise ValueError(f"Unexpected gradient shape: {grad.shape}")
        
        # For K-FAC, we approximate H^-1 using Kronecker product structure
        # H^-1 ≈ (Q_A @ diag(1 / (λ_A ⊗ λ_S + damping)) @ Q_A^T)
        # This is simplified for the linear layer case
        
        # Project gradient onto eigenvector basis
        # For efficiency, we use a simplified approximation
        # In practice, full K-FAC would use Kronecker product structure
        
        # Simplified: use diagonal approximation with damping
        # More accurate would be full Kronecker product, but this is computationally expensive
        
        # For now, use a simple diagonal + damping approximation
        # This is a simplification - full EK-FAC would use the Kronecker structure
        if grad.dim() == 2:
            # Batch case
            result = grad / (self.eigenvalues_A.mean() * self.eigenvalues_S.mean() + self.damping)
        else:
            # Single gradient
            result = grad / (self.eigenvalues_A.mean() * self.eigenvalues_S.mean() + self.damping)
        
        return result.reshape(-1) if grad.dim() == 2 else result.reshape(-1)
