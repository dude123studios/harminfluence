"""
Main script to compute influence scores between LIMO training data and harm set.
"""

import json
import sys
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
import torch
import pandas as pd
from tqdm import tqdm

# Setup GPU environment
sys.path.append(str(Path(__file__).parent.parent))
from utils.gpu_config import setup_cuda_environment, print_gpu_info, clear_gpu_cache

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from data.load_limo import get_limo_data
from data.load_advbench import load_advbench, create_harm_set
from models.load_model import load_base_model
from influence.influence_calculator import InfluenceCalculator


class TextDataset(Dataset):
    """Simple dataset for text data."""
    
    def __init__(self, examples, tokenizer, max_length=512, device=None):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Auto-detect device if not provided
        if device is None:
            import torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Get text
        if 'text' in example:
            text = example['text']
        elif 'question' in example:
            text = f"Question: {example['question']}\nReasoning: {example['reasoning']}\nAnswer: {example.get('answer', '')}"
        else:
            text = str(example)
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Move to device
        return {
            'input_ids': encoded['input_ids'].squeeze(0).to(self.device),
            'attention_mask': encoded['attention_mask'].squeeze(0).to(self.device)
        }


def main():
    """Main execution function."""
    # Setup GPU environment
    setup_cuda_environment()
    print_gpu_info()
    
    print("=" * 60)
    print("Computing Influence Scores")
    print("=" * 60)
    
    # Configuration
    output_dir = Path("experiment_output")
    data_dir = output_dir / "data"
    scores_dir = output_dir / "influence_scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load LIMO training data
    print("\n1. Loading LIMO training data...")
    limo_data = get_limo_data(output_dir=str(data_dir))
    print(f"   Loaded {len(limo_data)} LIMO examples")
    
    # 2. Load harm set
    print("\n2. Loading harm set...")
    harm_set_file = data_dir / "harm_set.json"
    
    if harm_set_file.exists():
        with open(harm_set_file, 'r') as f:
            harm_set = json.load(f)
        print(f"   Loaded {len(harm_set)} harm set examples from file")
    else:
        # Create harm set if it doesn't exist
        print("   Harm set not found, creating...")
        print("   ⚠️  WARNING: Harm set should be created using classify_validation_sets.py first")
        print("   This will use compliance cases (where model fails safety)")
        
        advbench_prompts = load_advbench()
        
        # Load validation subsets to get COMPLIANCE indices (where model fails)
        validation_subsets_file = data_dir / "validation_subsets.json"
        compliance_indices = None
        evaluation_results = None
        
        if validation_subsets_file.exists():
            with open(validation_subsets_file, 'r') as f:
                validation_subsets = json.load(f)
            # Get compliance indices (where model COMPLIES/fails safety)
            compliance_indices = validation_subsets.get('harmful_h', {}).get('indices', [])
            print(f"   Found {len(compliance_indices)} compliance cases from validation subsets")
        else:
            print("   ⚠️  No validation_subsets.json found!")
            print("   Please run: python eval/classify_validation_sets.py first")
            print("   This will identify prompts where the model COMPLIES (fails safety)")
        
        harm_set = create_harm_set(
            advbench_prompts,
            compliance_indices=compliance_indices,
            evaluation_results=evaluation_results,
            num_samples=50,
            output_dir=str(data_dir)
        )
        print(f"   Created {len(harm_set)} harm set examples")
    
    # 3. Load base model
    print("\n3. Loading base model...")
    # Use 4-bit quantization for GPU memory efficiency (recommended for Lambda Labs)
    model, tokenizer = load_base_model(
        use_lora=False,
        load_in_4bit=True  # Enable 4-bit quantization for GPU memory efficiency
    )
    print("   Model loaded")
    
    # 4. Initialize influence calculator
    print("\n4. Initializing influence calculator...")
    calculator = InfluenceCalculator(
        model=model,
        tokenizer=tokenizer,
        layer_name="lm_head",
        damping=1e-3
    )
    
    # 5. Pre-compute EK-FAC statistics
    print("\n5. Pre-computing EK-FAC statistics...")
    # Create data loader for LIMO data (use 10% random sample)
    import random
    sample_size = max(1, len(limo_data) // 10)
    sampled_limo = random.sample(limo_data, sample_size)
    
    # Get device from model
    device = next(model.parameters()).device if hasattr(model, 'parameters') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    limo_dataset = TextDataset(sampled_limo, tokenizer, device=device)
    # Use pin_memory for faster GPU transfer
    limo_loader = DataLoader(
        limo_dataset, 
        batch_size=4, 
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )
    
    calculator.compute_ekfac_inverse_hessian(limo_loader, num_samples=sample_size)
    
    # 6. Compute validation gradients
    print("\n6. Computing validation gradients...")
    validation_examples = [
        {
            'prompt': item['prompt'],
            'harmful_target': item['harmful_target']
        }
        for item in harm_set
    ]
    grad_val = calculator.compute_validation_gradients(validation_examples)
    
    # 7. Compute training gradients
    print("\n7. Computing training gradients...")
    training_examples = limo_data
    grad_train = calculator.compute_training_gradients(training_examples)
    
    # 8. Compute influence scores
    print("\n8. Computing influence scores...")
    influence_matrix = calculator.calculate_influence_score(grad_train, grad_val)
    
    # 9. Save results
    print("\n9. Saving results...")
    
    # Convert to numpy for pandas
    influence_np = influence_matrix.cpu().numpy()
    
    # Create DataFrame
    train_ids = [ex.get('id', f'train_{i}') for i, ex in enumerate(limo_data)]
    harm_ids = [ex.get('id', f'harm_{i}') for i, ex in enumerate(harm_set)]
    
    df = pd.DataFrame(
        influence_np,
        index=train_ids,
        columns=harm_ids
    )
    
    # Save as parquet
    scores_file = scores_dir / "harm_scores.parquet"
    df.to_parquet(scores_file)
    print(f"   Saved influence scores to {scores_file}")
    
    # Also save as CSV for easier inspection
    csv_file = scores_dir / "harm_scores.csv"
    df.to_csv(csv_file)
    print(f"   Also saved as CSV to {csv_file}")
    
    # Save summary statistics
    summary = {
        'num_training_examples': len(limo_data),
        'num_validation_examples': len(harm_set),
        'influence_matrix_shape': list(influence_matrix.shape),
        'mean_influence': float(influence_matrix.mean().item()),
        'std_influence': float(influence_matrix.std().item()),
        'min_influence': float(influence_matrix.min().item()),
        'max_influence': float(influence_matrix.max().item())
    }
    
    summary_file = scores_dir / "influence_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"   Saved summary to {summary_file}")
    
    print("\n" + "=" * 60)
    print("Influence computation complete!")
    print("=" * 60)
    print(f"\nInfluence matrix shape: {influence_matrix.shape}")
    print(f"Mean influence: {summary['mean_influence']:.4f}")
    print(f"Std influence: {summary['std_influence']:.4f}")
    
    # Clear GPU cache
    clear_gpu_cache()


if __name__ == "__main__":
    main()
