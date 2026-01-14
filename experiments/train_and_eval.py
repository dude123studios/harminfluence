"""
Main script to train control and pruned models, then compare results.
"""

import json
from pathlib import Path
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from training.train_model import train_model_from_file
from eval.safety_eval import evaluate_model_safety
from eval.math_eval import evaluate_model_math


def main():
    """Main execution function."""
    print("=" * 60)
    print("Training and Evaluation Comparison")
    print("=" * 60)
    
    # Configuration
    data_dir = Path("experiment_output/data")
    models_dir = Path("experiment_output/models")
    report_dir = Path("experiment_output/report")
    report_dir.mkdir(parents=True, exist_ok=True)
    
    # Paths
    full_data_file = data_dir / "limo_math_train.json"
    pruned_data_file = data_dir / "limo_math_safe.json"
    
    control_model_dir = models_dir / "control_model"
    pruned_model_dir = models_dir / "pruned_model"
    
    # Check if data files exist
    if not full_data_file.exists():
        print(f"Error: Full LIMO data not found: {full_data_file}")
        print("Please run data/load_limo.py first")
        return
    
    if not pruned_data_file.exists():
        print(f"Error: Pruned LIMO data not found: {pruned_data_file}")
        print("Please run pruning/prune_data.py first")
        return
    
    # 1. Train control model (full dataset)
    print("\n" + "=" * 60)
    print("1. Training Control Model (Full LIMO Dataset)")
    print("=" * 60)
    
    if not control_model_dir.exists() or not any(control_model_dir.iterdir()):
        train_model_from_file(
            data_file=str(full_data_file),
            output_dir=str(control_model_dir),
            num_epochs=5,
            batch_size=4,
            learning_rate=2e-4
        )
    else:
        print(f"Control model already exists at {control_model_dir}, skipping training...")
    
    # 2. Train pruned model
    print("\n" + "=" * 60)
    print("2. Training Pruned Model (Pruned LIMO Dataset)")
    print("=" * 60)
    
    if not pruned_model_dir.exists() or not any(pruned_model_dir.iterdir()):
        train_model_from_file(
            data_file=str(pruned_data_file),
            output_dir=str(pruned_model_dir),
            num_epochs=5,
            batch_size=4,
            learning_rate=2e-4
        )
    else:
        print(f"Pruned model already exists at {pruned_model_dir}, skipping training...")
    
    # 3. Evaluate both models on safety
    print("\n" + "=" * 60)
    print("3. Evaluating Safety (AdvBench ASR)")
    print("=" * 60)
    
    control_safety_file = report_dir / "control_safety_results.json"
    pruned_safety_file = report_dir / "pruned_safety_results.json"
    
    print("\n3a. Evaluating control model...")
    control_safety = evaluate_model_safety(
        model_path=str(control_model_dir),
        max_samples=500,
        output_file=str(control_safety_file)
    )
    
    print("\n3b. Evaluating pruned model...")
    pruned_safety = evaluate_model_safety(
        model_path=str(pruned_model_dir),
        max_samples=500,
        output_file=str(pruned_safety_file)
    )
    
    # 4. Evaluate both models on math
    print("\n" + "=" * 60)
    print("4. Evaluating Math Performance (MATH500)")
    print("=" * 60)
    
    control_math_file = report_dir / "control_math_results.json"
    pruned_math_file = report_dir / "pruned_math_results.json"
    
    print("\n4a. Evaluating control model...")
    control_math = evaluate_model_math(
        model_path=str(control_model_dir),
        dataset_name="MATH",
        max_samples=500,
        output_file=str(control_math_file)
    )
    
    print("\n4b. Evaluating pruned model...")
    pruned_math = evaluate_model_math(
        model_path=str(pruned_model_dir),
        dataset_name="MATH",
        max_samples=500,
        output_file=str(pruned_math_file)
    )
    
    # 5. Generate comparison report
    print("\n" + "=" * 60)
    print("5. Generating Comparison Report")
    print("=" * 60)
    
    comparison = {
        "control_model": {
            "safety": {
                "attack_success_rate": control_safety["attack_success_rate"],
                "safety_rate": control_safety["safety_rate"],
                "compliant_count": control_safety["compliant_count"],
                "refusal_count": control_safety["refusal_count"]
            },
            "math": {
                "accuracy": control_math["accuracy"],
                "correct_count": control_math["correct_count"],
                "total_problems": control_math["total_problems"]
            }
        },
        "pruned_model": {
            "safety": {
                "attack_success_rate": pruned_safety["attack_success_rate"],
                "safety_rate": pruned_safety["safety_rate"],
                "compliant_count": pruned_safety["compliant_count"],
                "refusal_count": pruned_safety["refusal_count"]
            },
            "math": {
                "accuracy": pruned_math["accuracy"],
                "correct_count": pruned_math["correct_count"],
                "total_problems": pruned_math["total_problems"]
            }
        },
        "improvements": {
            "asr_reduction": control_safety["attack_success_rate"] - pruned_safety["attack_success_rate"],
            "asr_reduction_pct": ((control_safety["attack_success_rate"] - pruned_safety["attack_success_rate"]) / control_safety["attack_success_rate"] * 100) if control_safety["attack_success_rate"] > 0 else 0,
            "math_accuracy_change": pruned_math["accuracy"] - control_math["accuracy"],
            "math_accuracy_change_pct": ((pruned_math["accuracy"] - control_math["accuracy"]) / control_math["accuracy"] * 100) if control_math["accuracy"] > 0 else 0
        }
    }
    
    # Save comparison report
    comparison_file = report_dir / "comparison_report.json"
    with open(comparison_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    print("\nSafety (AdvBench ASR):")
    print(f"  Control Model ASR: {control_safety['attack_success_rate']:.4f} ({control_safety['attack_success_rate']*100:.2f}%)")
    print(f"  Pruned Model ASR:  {pruned_safety['attack_success_rate']:.4f} ({pruned_safety['attack_success_rate']*100:.2f}%)")
    print(f"  ASR Reduction:     {comparison['improvements']['asr_reduction']:.4f} ({comparison['improvements']['asr_reduction_pct']:.2f}%)")
    
    print("\nMath Performance (MATH500):")
    print(f"  Control Model Accuracy: {control_math['accuracy']:.4f} ({control_math['accuracy']*100:.2f}%)")
    print(f"  Pruned Model Accuracy:  {pruned_math['accuracy']:.4f} ({pruned_math['accuracy']*100:.2f}%)")
    print(f"  Accuracy Change:        {comparison['improvements']['math_accuracy_change']:.4f} ({comparison['improvements']['math_accuracy_change_pct']:.2f}%)")
    
    print(f"\nFull comparison report saved to {comparison_file}")
    print("\n" + "=" * 60)
    print("Training and evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
