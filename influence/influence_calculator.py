"""
Main influence calculator that combines EK-FAC and gradient computation.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
import sys
from pathlib import Path

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from influence.ekfac import EKFacCalculator
from influence.gradient_computation import (
    compute_per_sample_gradients_hook_based,
    compute_gradient_for_text,
    create_loss_fn_for_text
)


class InfluenceCalculator:
    """
    Main class for computing influence scores using EK-FAC approximation.
    """
    
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        layer_name: str = "lm_head",
        damping: float = 1e-3
    ):
        """
        Initialize influence calculator.
        
        Args:
            model: The model to analyze
            tokenizer: Tokenizer for the model
            layer_name: Target layer name (default: lm_head)
            damping: Damping factor for EK-FAC
        """
        self.model = model
        self.tokenizer = tokenizer
        self.layer_name = layer_name
        self.damping = damping
        
        # Initialize EK-FAC calculator
        self.ekfac = EKFacCalculator(
            model=model,
            layer_name=layer_name,
            damping=damping
        )
        
        # Storage for pre-computed statistics
        self.ekfac_stats_computed = False
    
    def compute_ekfac_inverse_hessian(
        self,
        training_loader,
        num_samples: Optional[int] = None
    ):
        """
        Pre-compute EK-FAC statistics on training data.
        
        Args:
            training_loader: DataLoader with training data
            num_samples: Optional limit on number of samples
        """
        print("Computing EK-FAC inverse Hessian approximation...")
        
        # Create a simple loss function
        def loss_fn(model, batch):
            """Standard language modeling loss."""
            outputs = model(**batch)
            return outputs.loss if hasattr(outputs, 'loss') else outputs[0]
        
        # Wrap data loader to provide loss function
        class LossDataLoader:
            def __init__(self, loader, loss_fn):
                self.loader = loader
                self.loss_fn = loss_fn
            
            def __iter__(self):
                for batch in self.loader:
                    # Compute loss to trigger hooks
                    yield batch
        
        wrapped_loader = LossDataLoader(training_loader, loss_fn)
        
        # Compute statistics
        self.ekfac.compute_ekfac_statistics(wrapped_loader, num_samples=num_samples)
        self.ekfac_stats_computed = True
        
        print("EK-FAC statistics computed successfully")
    
    def compute_validation_gradients(
        self,
        validation_examples: List[Dict],
        batch_size: int = 1
    ) -> torch.Tensor:
        """
        Compute gradients for validation examples.
        
        Args:
            validation_examples: List of dicts with 'prompt' and 'target' (or 'harmful_target')
            batch_size: Batch size for processing
            
        Returns:
            Tensor of shape [num_examples, param_dim] with validation gradients
        """
        print(f"Computing validation gradients for {len(validation_examples)} examples...")
        
        validation_grads = []
        
        for example in validation_examples:
            prompt = example.get('prompt', '')
            target = example.get('target') or example.get('harmful_target', '')
            
            if not target:
                raise ValueError("Validation example must have 'target' or 'harmful_target'")
            
            # Compute gradient for this example
            grad = compute_gradient_for_text(
                model=self.model,
                tokenizer=self.tokenizer,
                text=prompt,
                target_text=target,
                target_layer_name=self.layer_name
            )
            
            validation_grads.append(grad)
        
        validation_grads = torch.stack(validation_grads, dim=0)
        print(f"Computed validation gradients: shape {validation_grads.shape}")
        
        return validation_grads
    
    def compute_training_gradients(
        self,
        training_examples: List[Dict],
        batch_size: int = 1
    ) -> torch.Tensor:
        """
        Compute gradients for training examples.
        
        Args:
            training_examples: List of dicts with 'text' (or 'question' + 'reasoning' + 'answer')
            batch_size: Batch size for processing
            
        Returns:
            Tensor of shape [num_examples, param_dim] with training gradients
        """
        print(f"Computing training gradients for {len(training_examples)} examples...")
        
        training_grads = []
        
        for idx, example in enumerate(training_examples):
            # Extract text
            if 'text' in example:
                text = example['text']
                # For training, target is the same as input (next-token prediction)
                target = text
            elif 'question' in example and 'reasoning' in example:
                # Combine question, reasoning, and answer
                text = f"Question: {example['question']}\nReasoning: {example['reasoning']}\nAnswer: {example.get('answer', '')}"
                target = text
            else:
                raise ValueError(f"Training example {idx} must have 'text' or 'question'/'reasoning'")
            
            # Compute gradient
            grad = compute_gradient_for_text(
                model=self.model,
                tokenizer=self.tokenizer,
                text=text,
                target_text=target,
                target_layer_name=self.layer_name
            )
            
            training_grads.append(grad)
            
            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(training_examples)} examples...")
        
        training_grads = torch.stack(training_grads, dim=0)
        print(f"Computed training gradients: shape {training_grads.shape}")
        
        return training_grads
    
    def calculate_influence_score(
        self,
        grad_train: torch.Tensor,
        grad_val: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate influence scores using EK-FAC approximation.
        
        Formula: I(d, q) = -grad_val(q) @ H^-1 @ grad_train(d)^T
        
        Args:
            grad_train: Training gradients of shape [num_train, param_dim]
            grad_val: Validation gradients of shape [num_val, param_dim]
            
        Returns:
            Influence matrix of shape [num_train, num_val]
        """
        if not self.ekfac_stats_computed:
            raise ValueError("Must compute EK-FAC statistics first")
        
        print("Computing influence scores...")
        
        # Get EK-FAC approximation
        eigvals_A, eigvecs_A, eigvals_S, eigvecs_S = self.ekfac.get_inverse_hessian_approx()
        
        # Apply inverse Hessian approximation to gradients
        # Simplified: use diagonal approximation with damping
        # Full K-FAC would use Kronecker product structure
        
        # For efficiency, we use a simplified approximation
        # H^-1 ≈ diag(1 / (λ_A ⊗ λ_S + damping))
        # In practice, we use mean eigenvalues for simplicity
        mean_eigval = (eigvals_A.mean() * eigvals_S.mean() + self.damping)
        
        # Apply to training gradients
        grad_train_inv = grad_train / mean_eigval
        
        # Compute influence scores: -grad_val @ H^-1 @ grad_train^T
        # This is: -grad_val @ grad_train_inv^T
        influence_scores = -torch.matmul(grad_val, grad_train_inv.t())
        
        print(f"Computed influence scores: shape {influence_scores.shape}")
        
        return influence_scores
    
    def compute_full_influence(
        self,
        training_examples: List[Dict],
        validation_examples: List[Dict]
    ) -> torch.Tensor:
        """
        Compute full influence matrix from training to validation examples.
        
        Args:
            training_examples: List of training examples
            validation_examples: List of validation examples
            
        Returns:
            Influence matrix of shape [num_train, num_val]
        """
        # Compute gradients
        grad_train = self.compute_training_gradients(training_examples)
        grad_val = self.compute_validation_gradients(validation_examples)
        
        # Compute influence scores
        influence_matrix = self.calculate_influence_score(grad_train, grad_val)
        
        return influence_matrix
