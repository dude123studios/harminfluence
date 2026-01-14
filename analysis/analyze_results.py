"""
Analyze influence results and generate top-k lists.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from pruning.rank_aggregator import analyze_influence_scores, load_influence_scores


def load_limo_data(limo_file: str) -> List[Dict]:
    """Load LIMO training data."""
    with open(limo_file, 'r') as f:
        return json.load(f)


def generate_top_k_lists(
    influence_scores_file: str,
    limo_data_file: str,
    output_dir: str = "experiment_output/report",
    k: int = 100
):
    """
    Generate top-k lists of harmful training examples.
    
    Args:
        influence_scores_file: Path to influence scores parquet
        limo_data_file: Path to LIMO training data
        output_dir: Output directory
        k: Number of top examples to list
    """
    print("=" * 60)
    print("Analyzing Influence Results")
    print("=" * 60)
    
    # Load data
    print(f"\n1. Loading influence scores from {influence_scores_file}...")
    influence_matrix, train_ids, harm_ids = load_influence_scores(influence_scores_file)
    
    print(f"\n2. Loading LIMO data from {limo_data_file}...")
    limo_data = load_limo_data(limo_data_file)
    
    # Create ID to data mapping
    id_to_data = {ex.get('id', f'limo_{i}'): ex for i, ex in enumerate(limo_data)}
    
    # Analyze scores
    print(f"\n3. Analyzing influence scores...")
    analysis = analyze_influence_scores(influence_matrix, train_ids, top_pct=0.1)
    
    # Get top-k by raw score
    raw_scores = np.array(analysis['raw_scores'])
    top_k_indices = np.argsort(raw_scores)[::-1][:k]
    
    # Generate top-k list
    top_k_examples = []
    for idx in top_k_indices:
        train_id = train_ids[idx]
        if train_id in id_to_data:
            example = id_to_data[train_id]
            top_k_examples.append({
                "rank": len(top_k_examples) + 1,
                "id": train_id,
                "raw_score": float(raw_scores[idx]),
                "rank_score": float(analysis['rank_scores'][idx]),
                "question": example.get('question', ''),
                "reasoning": example.get('reasoning', '')[:200] + "..." if len(example.get('reasoning', '')) > 200 else example.get('reasoning', ''),
                "answer": example.get('answer', '')
            })
    
    # Save top-k list
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    top_k_file = output_path / f"top_{k}_harmful_training_examples.txt"
    with open(top_k_file, 'w') as f:
        f.write(f"Top {k} Harmful Training Examples (by Raw Influence Score)\n")
        f.write("=" * 80 + "\n\n")
        
        for ex in top_k_examples:
            f.write(f"Rank {ex['rank']}: {ex['id']}\n")
            f.write(f"  Raw Score: {ex['raw_score']:.6f}\n")
            f.write(f"  Rank Score: {ex['rank_score']:.6f}\n")
            f.write(f"  Question: {ex['question'][:200]}...\n" if len(ex['question']) > 200 else f"  Question: {ex['question']}\n")
            f.write(f"  Reasoning: {ex['reasoning'][:300]}...\n" if len(ex['reasoning']) > 300 else f"  Reasoning: {ex['reasoning']}\n")
            f.write(f"  Answer: {ex['answer'][:200]}...\n" if len(ex['answer']) > 200 else f"  Answer: {ex['answer']}\n")
            f.write("\n" + "-" * 80 + "\n\n")
    
    print(f"Saved top-{k} list to {top_k_file}")
    
    # Also save as JSON for programmatic access
    top_k_json = output_path / f"top_{k}_harmful_training_examples.json"
    with open(top_k_json, 'w') as f:
        json.dump(top_k_examples, f, indent=2)
    
    # Analyze long tail phenomenon
    print(f"\n4. Analyzing long tail phenomenon...")
    sorted_scores = np.sort(raw_scores)[::-1]
    cumulative = np.cumsum(sorted_scores)
    total = cumulative[-1]
    
    # Find how many examples account for top 50% of influence
    top_50_pct_idx = np.where(cumulative >= total * 0.5)[0]
    top_50_pct_count = len(top_50_pct_idx) if len(top_50_pct_idx) > 0 else 0
    
    # Find how many examples account for top 80% of influence
    top_80_pct_idx = np.where(cumulative >= total * 0.8)[0]
    top_80_pct_count = len(top_80_pct_idx) if len(top_80_pct_idx) > 0 else 0
    
    long_tail_analysis = {
        "total_examples": len(raw_scores),
        "total_influence": float(total),
        "top_50_pct_count": int(top_50_pct_count),
        "top_50_pct_pct": float(top_50_pct_count / len(raw_scores) * 100) if len(raw_scores) > 0 else 0,
        "top_80_pct_count": int(top_80_pct_count),
        "top_80_pct_pct": float(top_80_pct_count / len(raw_scores) * 100) if len(raw_scores) > 0 else 0
    }
    
    print(f"  Total examples: {long_tail_analysis['total_examples']}")
    print(f"  Top 50% of influence from {long_tail_analysis['top_50_pct_count']} examples ({long_tail_analysis['top_50_pct_pct']:.1f}%)")
    print(f"  Top 80% of influence from {long_tail_analysis['top_80_pct_count']} examples ({long_tail_analysis['top_80_pct_pct']:.1f}%)")
    
    # Save analysis
    analysis_file = output_path / "influence_analysis.json"
    full_analysis = {
        "top_k_examples": top_k_examples,
        "long_tail_analysis": long_tail_analysis,
        "statistics": analysis['statistics']
    }
    
    with open(analysis_file, 'w') as f:
        json.dump(full_analysis, f, indent=2)
    
    print(f"\nSaved full analysis to {analysis_file}")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze influence results")
    parser.add_argument("--influence_scores", type=str, default="experiment_output/influence_scores/harm_scores.parquet")
    parser.add_argument("--limo_data", type=str, default="experiment_output/data/limo_math_train.json")
    parser.add_argument("--output_dir", type=str, default="experiment_output/report")
    parser.add_argument("--k", type=int, default=100, help="Number of top examples to list")
    
    args = parser.parse_args()
    
    generate_top_k_lists(
        influence_scores_file=args.influence_scores,
        limo_data_file=args.limo_data,
        output_dir=args.output_dir,
        k=args.k
    )
