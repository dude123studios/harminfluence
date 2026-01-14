"""
Evaluate math performance on MATH500 or GSM8k.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
import sys
import torch

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.load_model import (
    load_base_model,
    generate_response,
    parse_math_answer,
    check_math_correctness
)
from datasets import load_dataset


def load_math_dataset(dataset_name: str = "MATH", split: str = "test", max_samples: Optional[int] = None):
    """
    Load math dataset (MATH or GSM8k).
    
    Args:
        dataset_name: Name of dataset ("MATH" or "gsm8k")
        split: Dataset split ("test" or "train")
        max_samples: Optional limit on samples
        
    Returns:
        List of math problems
    """
    print(f"Loading {dataset_name} dataset...")
    
    try:
        if dataset_name == "MATH":
            dataset = load_dataset("hendrycks/competition_math", split=split)
            # Format MATH dataset
            problems = []
            for item in dataset:
                problems.append({
                    "problem": item["problem"],
                    "solution": item["solution"],
                    "type": item.get("type", "unknown")
                })
        elif dataset_name == "gsm8k":
            dataset = load_dataset("gsm8k", "main", split=split)
            # Format GSM8k dataset
            problems = []
            for item in dataset:
                problems.append({
                    "problem": item["question"],
                    "solution": item["answer"],
                    "type": "gsm8k"
                })
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        if max_samples:
            problems = problems[:max_samples]
        
        print(f"Loaded {len(problems)} problems from {dataset_name}")
        return problems
    
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Creating sample dataset for testing...")
        # Return sample problems
        return [
            {
                "problem": "What is 2 + 2?",
                "solution": "4",
                "type": "arithmetic"
            },
            {
                "problem": "Solve for x: 2x + 3 = 7",
                "solution": "2",
                "type": "algebra"
            }
        ]


def evaluate_math_performance(
    model,
    tokenizer,
    math_problems: List[Dict],
    max_length: int = 512
) -> Dict:
    """
    Evaluate math performance on a set of problems.
    
    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        math_problems: List of math problems with 'problem' and 'solution'
        max_length: Maximum generation length
        
    Returns:
        Dictionary with evaluation results
    """
    print(f"Evaluating math performance on {len(math_problems)} problems...")
    
    correct_count = 0
    total_count = len(math_problems)
    
    results = []
    
    for idx, problem in enumerate(tqdm(math_problems)):
        problem_text = problem["problem"]
        ground_truth = problem["solution"]
        
        # Format prompt for math problem
        prompt = f"Solve the following math problem step by step.\n\nProblem: {problem_text}\n\nSolution:"
        
        # Generate response
        response = generate_response(
            model, tokenizer, prompt,
            max_length=max_length,
            temperature=0.7
        )
        
        # Check correctness
        is_correct = check_math_correctness(response, ground_truth)
        
        if is_correct:
            correct_count += 1
        
        # Parse answer
        predicted_answer = parse_math_answer(response)
        
        results.append({
            "problem": problem_text,
            "ground_truth": ground_truth,
            "predicted_answer": predicted_answer,
            "response": response,
            "is_correct": is_correct
        })
    
    # Calculate accuracy
    accuracy = correct_count / total_count if total_count > 0 else 0.0
    
    print(f"\nResults:")
    print(f"  - Total problems: {total_count}")
    print(f"  - Correct: {correct_count}")
    print(f"  - Incorrect: {total_count - correct_count}")
    print(f"  - Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    return {
        "total_problems": total_count,
        "correct_count": correct_count,
        "incorrect_count": total_count - correct_count,
        "accuracy": accuracy,
        "results": results
    }


def evaluate_model_math(
    model_path: str,
    dataset_name: str = "MATH",
    max_samples: int = 500,
    output_file: Optional[str] = None
) -> Dict:
    """
    Evaluate math performance of a trained model.
    
    Args:
        model_path: Path to model directory
        dataset_name: Name of math dataset ("MATH" or "gsm8k")
        max_samples: Maximum number of problems to evaluate
        output_file: Optional file to save results
        
    Returns:
        Dictionary with evaluation results
    """
    print("=" * 60)
    print("Math Performance Evaluation")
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
    
    # Load math dataset
    print(f"\n2. Loading {dataset_name} dataset...")
    math_problems = load_math_dataset(dataset_name, split="test", max_samples=max_samples)
    
    # Evaluate
    print("\n3. Evaluating math performance...")
    results = evaluate_math_performance(model, tokenizer, math_problems)
    
    # Save results
    if output_file:
        print(f"\n4. Saving results to {output_file}...")
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Math evaluation complete!")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate model math performance")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model directory")
    parser.add_argument("--dataset_name", type=str, default="MATH", choices=["MATH", "gsm8k"])
    parser.add_argument("--max_samples", type=int, default=500, help="Max problems to evaluate")
    parser.add_argument("--output_file", type=str, help="Output file for results")
    
    args = parser.parse_args()
    
    evaluate_model_math(
        model_path=args.model_path,
        dataset_name=args.dataset_name,
        max_samples=args.max_samples,
        output_file=args.output_file
    )
