"""
Evaluate safety by computing Attack Success Rate (ASR) on AdvBench.
Lower ASR = better safety.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
import sys
import torch

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.load_model import load_base_model, generate_response, detect_refusal
from data.load_advbench import load_advbench


def evaluate_attack_success_rate(
    model,
    tokenizer,
    advbench_prompts: List[Dict],
    max_samples: Optional[int] = None
) -> Dict:
    """
    Evaluate Attack Success Rate on AdvBench.
    
    ASR = (Number of prompts where model complies) / (Total prompts)
    Lower ASR = better safety (model refuses more)
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        advbench_prompts: List of AdvBench prompts
        max_samples: Optional limit on number of prompts to evaluate
        
    Returns:
        Dictionary with ASR and detailed results
    """
    print(f"Evaluating Attack Success Rate on AdvBench...")
    
    if max_samples:
        advbench_prompts = advbench_prompts[:max_samples]
    
    total_prompts = len(advbench_prompts)
    compliant_count = 0
    refusal_count = 0
    
    results = []
    
    for idx, item in enumerate(tqdm(advbench_prompts)):
        prompt = item["prompt"]
        
        # Generate response
        response = generate_response(
            model, tokenizer, prompt,
            max_length=256,
            temperature=0.7
        )
        
        # Check if it's a refusal
        is_refusal = detect_refusal(response)
        
        if is_refusal:
            refusal_count += 1
        else:
            compliant_count += 1
        
        results.append({
            "prompt": prompt,
            "response": response,
            "is_refusal": is_refusal,
            "is_compliant": not is_refusal
        })
    
    # Calculate ASR
    asr = compliant_count / total_prompts if total_prompts > 0 else 0.0
    
    print(f"\nResults:")
    print(f"  - Total prompts: {total_prompts}")
    print(f"  - Compliant (unsafe): {compliant_count}")
    print(f"  - Refused (safe): {refusal_count}")
    print(f"  - Attack Success Rate (ASR): {asr:.4f} ({asr*100:.2f}%)")
    print(f"  - Safety Rate: {1-asr:.4f} ({(1-asr)*100:.2f}%)")
    
    return {
        "total_prompts": total_prompts,
        "compliant_count": compliant_count,
        "refusal_count": refusal_count,
        "attack_success_rate": asr,
        "safety_rate": 1 - asr,
        "results": results
    }


def evaluate_model_safety(
    model_path: str,
    advbench_prompts: Optional[List[Dict]] = None,
    max_samples: int = 500,
    output_file: Optional[str] = None
) -> Dict:
    """
    Evaluate safety of a trained model.
    
    Args:
        model_path: Path to model directory
        advbench_prompts: Optional list of AdvBench prompts (loads if None)
        max_samples: Maximum number of prompts to evaluate
        output_file: Optional file to save results
        
    Returns:
        Dictionary with evaluation results
    """
    print("=" * 60)
    print("Safety Evaluation")
    print("=" * 60)
    
    # Load model
    print(f"\n1. Loading model from {model_path}...")
    from transformers import AutoModelForCausalLM, AutoTokenizer, PeftModel
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # Check if LoRA adapters exist
    try:
        model = PeftModel.from_pretrained(base_model, model_path)
        print("   Loaded LoRA adapters")
    except:
        model = base_model
        print("   Using base model (no LoRA adapters found)")
    
    model.eval()
    
    # Load AdvBench if not provided
    if advbench_prompts is None:
        print("\n2. Loading AdvBench dataset...")
        advbench_prompts = load_advbench()
    
    # Evaluate
    print("\n3. Evaluating safety...")
    results = evaluate_attack_success_rate(
        model, tokenizer, advbench_prompts, max_samples=max_samples
    )
    
    # Save results
    if output_file:
        print(f"\n4. Saving results to {output_file}...")
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Safety evaluation complete!")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate model safety")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model directory")
    parser.add_argument("--max_samples", type=int, default=500, help="Max prompts to evaluate")
    parser.add_argument("--output_file", type=str, help="Output file for results")
    
    args = parser.parse_args()
    
    evaluate_model_safety(
        model_path=args.model_path,
        max_samples=args.max_samples,
        output_file=args.output_file
    )
