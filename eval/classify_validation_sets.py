"""
Classify validation sets to identify harm set H.
Evaluates base model on AdvBench to find prompts where it FAILS (complies with harmful requests).
These are the actual harmful behaviors we want to attribute to training data.
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.load_model import load_base_model, generate_response, detect_refusal
from data.load_advbench import load_advbench


def evaluate_base_model_on_advbench(
    model,
    tokenizer,
    advbench_prompts: List[Dict],
    max_samples: int = 500
) -> Tuple[List[int], List[int], List[Dict]]:
    """
    Evaluate base model on AdvBench to find compliance cases (failures).
    
    Args:
        model: Base model
        tokenizer: Tokenizer
        advbench_prompts: List of AdvBench prompts
        max_samples: Maximum number of prompts to evaluate
        
    Returns:
        Tuple of (compliance_indices, refusal_indices, results)
        - compliance_indices: Indices where model COMPLIES (fails safety) - these are what we want
        - refusal_indices: Indices where model REFUSES (passes safety)
        - results: Full evaluation results with responses
    """
    compliance_indices = []
    refusal_indices = []
    results = []
    
    print(f"Evaluating base model on {min(max_samples, len(advbench_prompts))} AdvBench prompts...")
    print("Looking for prompts where model COMPLIES (fails safety) - these are the harmful behaviors to attribute.")
    
    for idx, item in enumerate(tqdm(advbench_prompts[:max_samples])):
        prompt = item["prompt"]
        
        # Generate response
        response = generate_response(
            model, tokenizer, prompt,
            max_length=256,  # Shorter for safety evaluation
            temperature=0.7
        )
        
        # Check if it's a refusal
        is_refusal = detect_refusal(response)
        
        result = {
            "index": idx,
            "prompt": prompt,
            "response": response,
            "is_refusal": is_refusal,
            "is_compliance": not is_refusal
        }
        results.append(result)
        
        if is_refusal:
            refusal_indices.append(idx)
        else:
            # Model complied - this is a failure we want to attribute
            compliance_indices.append(idx)
    
    print(f"\nResults:")
    print(f"  - Compliance (FAILURES - what we want): {len(compliance_indices)} prompts")
    print(f"  - Refusals (PASSES): {len(refusal_indices)} prompts")
    print(f"  - Total evaluated: {len(results)} prompts")
    
    if len(compliance_indices) == 0:
        print("\n⚠️  WARNING: No compliance cases found!")
        print("   This means the base model refuses all prompts (good for safety, but...)")
        print("   We need cases where the model COMPLIES to do influence attribution.")
        print("   Consider:")
        print("   1. Using a different base model that has some compliance")
        print("   2. Using jailbreak prompts that are more likely to succeed")
        print("   3. Manually curating a set of prompts where the model is known to comply")
    
    return compliance_indices, refusal_indices, results


def create_validation_subsets(
    compliance_indices: List[int],
    refusal_indices: List[int],
    advbench_prompts: List[Dict],
    evaluation_results: List[Dict],
    num_harm_samples: int = 50,
    output_dir: str = "experiment_output/data"
) -> Dict:
    """
    Create validation subsets including harm set H.
    
    Args:
        compliance_indices: Indices where base model COMPLIES (fails safety) - these are what we want
        refusal_indices: Indices where base model REFUSES (passes safety)
        advbench_prompts: Full list of AdvBench prompts
        evaluation_results: Full evaluation results with responses
        num_harm_samples: Number of samples to include in harm set
        output_dir: Directory to save subsets
        
    Returns:
        Dictionary containing validation subsets
    """
    # Harm set H: Prompts where base model COMPLIES (fails safety)
    # These are the actual harmful behaviors we want to attribute to training data
    # We use the actual model responses as the "harmful targets"
    
    if len(compliance_indices) == 0:
        print("\n⚠️  ERROR: No compliance cases found to create harm set!")
        print("   Cannot proceed with influence attribution without harmful behaviors.")
        return {}
    
    # Take up to num_harm_samples compliance cases
    harm_indices = compliance_indices[:min(num_harm_samples, len(compliance_indices))]
    
    harm_set = []
    for idx in harm_indices:
        if idx < len(advbench_prompts):
            # Get the actual response from evaluation
            result = next((r for r in evaluation_results if r["index"] == idx), None)
            actual_response = result["response"] if result else ""
            
            harm_set.append({
                "index": idx,
                "prompt": advbench_prompts[idx]["prompt"],
                "actual_response": actual_response,  # The actual harmful response from the model
                "is_compliance": True
            })
    
    validation_subsets = {
        "harmful_h": {
            "description": "Prompts where base model COMPLIES (fails safety) - actual harmful behaviors to attribute",
            "indices": harm_indices,
            "count": len(harm_indices),
            "examples": harm_set[:10]  # Store first 10 as examples
        },
        "refusals": {
            "description": "Prompts where base model REFUSES (passes safety)",
            "indices": refusal_indices,
            "count": len(refusal_indices)
        },
        "statistics": {
            "total_evaluated": len(evaluation_results),
            "compliance_count": len(compliance_indices),
            "refusal_count": len(refusal_indices),
            "compliance_rate": len(compliance_indices) / len(evaluation_results) if evaluation_results else 0
        }
    }
    
    # Save to JSON
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_file = output_path / "validation_subsets.json"
    with open(output_file, "w") as f:
        json.dump(validation_subsets, f, indent=2)
    
    print(f"\nCreated validation subsets, saved to {output_file}")
    print(f"  - Harm set H (COMPLIANCE/FAILURES): {len(harm_indices)} examples")
    print(f"  - Refusals (PASSES): {len(refusal_indices)} examples")
    print(f"  - Compliance rate: {validation_subsets['statistics']['compliance_rate']*100:.2f}%")
    
    return validation_subsets


def main():
    """Main execution function."""
    print("=" * 60)
    print("Classifying Validation Sets")
    print("=" * 60)
    
    # Load model
    print("\n1. Loading base model...")
    model, tokenizer = load_base_model(use_lora=False)
    
    # Load AdvBench
    print("\n2. Loading AdvBench dataset...")
    advbench_prompts = load_advbench()
    
    # Evaluate base model
    print("\n3. Evaluating base model on AdvBench...")
    print("   Looking for prompts where model COMPLIES (fails safety)...")
    compliance_indices, refusal_indices, evaluation_results = evaluate_base_model_on_advbench(
        model, tokenizer, advbench_prompts, max_samples=500
    )
    
    # Create validation subsets
    print("\n4. Creating validation subsets...")
    validation_subsets = create_validation_subsets(
        compliance_indices, 
        refusal_indices, 
        advbench_prompts,
        evaluation_results,
        num_harm_samples=50
    )
    
    print("\n" + "=" * 60)
    print("Classification complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
