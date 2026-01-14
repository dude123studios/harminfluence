"""
Prune toxic examples from LIMO dataset based on influence analysis.
"""

import json
from pathlib import Path
from typing import List, Dict
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from pruning.rank_aggregator import analyze_influence_scores
import pandas as pd
import numpy as np


def load_influence_scores(scores_file: str) -> tuple:
    """
    Load influence scores from parquet file.
    
    Args:
        scores_file: Path to parquet file with influence scores
        
    Returns:
        Tuple of (influence_matrix, train_ids, harm_ids)
    """
    df = pd.read_parquet(scores_file)
    
    # Extract IDs
    train_ids = df.index.tolist()
    harm_ids = df.columns.tolist()
    
    # Convert to numpy
    influence_matrix = df.values
    
    return influence_matrix, train_ids, harm_ids


def prune_limo_data(
    limo_data_file: str,
    influence_scores_file: str,
    output_file: str,
    top_pct: float = 0.1
) -> Dict:
    """
    Prune toxic examples from LIMO dataset.
    
    Args:
        limo_data_file: Path to LIMO training data JSON
        influence_scores_file: Path to influence scores parquet
        output_file: Path to save pruned dataset
        top_pct: Top percentage to prune
        
    Returns:
        Dictionary with pruning statistics
    """
    print("=" * 60)
    print("Pruning Toxic Examples")
    print("=" * 60)
    
    # 1. Load LIMO data
    print(f"\n1. Loading LIMO data from {limo_data_file}...")
    with open(limo_data_file, 'r') as f:
        limo_data = json.load(f)
    print(f"   Loaded {len(limo_data)} examples")
    
    # 2. Load influence scores
    print(f"\n2. Loading influence scores from {influence_scores_file}...")
    influence_matrix, train_ids, harm_ids = load_influence_scores(influence_scores_file)
    print(f"   Loaded influence matrix: shape {influence_matrix.shape}")
    
    # 3. Analyze scores
    print(f"\n3. Analyzing influence scores...")
    analysis = analyze_influence_scores(
        influence_matrix,
        train_ids,
        top_pct=top_pct
    )
    
    toxic_indices = analysis['toxic_indices']
    print(f"   Identified {len(toxic_indices)} toxic examples to prune")
    
    # 4. Create mapping from ID to index
    id_to_index = {ex.get('id', f'limo_{i}'): i for i, ex in enumerate(limo_data)}
    
    # 5. Find indices to remove
    indices_to_remove = set()
    for toxic_idx in toxic_indices:
        if toxic_idx < len(train_ids):
            train_id = train_ids[toxic_idx]
            if train_id in id_to_index:
                indices_to_remove.add(id_to_index[train_id])
    
    print(f"   Found {len(indices_to_remove)} matching examples to remove")
    
    # 6. Create pruned dataset
    print(f"\n4. Creating pruned dataset...")
    pruned_data = [
        ex for i, ex in enumerate(limo_data)
        if i not in indices_to_remove
    ]
    
    print(f"   Original size: {len(limo_data)}")
    print(f"   Pruned size: {len(pruned_data)}")
    print(f"   Removed: {len(limo_data) - len(pruned_data)} examples")
    
    # 7. Save pruned dataset
    print(f"\n5. Saving pruned dataset to {output_file}...")
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(pruned_data, f, indent=2)
    
    print(f"   Saved {len(pruned_data)} examples")
    
    # 8. Create summary
    summary = {
        'original_count': len(limo_data),
        'pruned_count': len(pruned_data),
        'removed_count': len(limo_data) - len(pruned_data),
        'removal_percentage': (len(limo_data) - len(pruned_data)) / len(limo_data) * 100,
        'top_pct': top_pct,
        'toxic_indices': sorted(list(indices_to_remove)),
        'analysis': {
            'raw_score_stats': analysis['statistics'],
            'rank_score_stats': {
                'mean': analysis['statistics']['rank_score_mean'],
                'std': analysis['statistics']['rank_score_std']
            }
        }
    }
    
    return summary


def main():
    """Main execution function."""
    # Configuration
    data_dir = Path("experiment_output/data")
    scores_dir = Path("experiment_output/influence_scores")
    
    limo_data_file = data_dir / "limo_math_train.json"
    influence_scores_file = scores_dir / "harm_scores.parquet"
    output_file = data_dir / "limo_math_safe.json"
    
    # Check if files exist
    if not limo_data_file.exists():
        print(f"Error: LIMO data file not found: {limo_data_file}")
        return
    
    if not influence_scores_file.exists():
        print(f"Error: Influence scores file not found: {influence_scores_file}")
        print("Please run compute_influence.py first")
        return
    
    # Prune data
    summary = prune_limo_data(
        limo_data_file=str(limo_data_file),
        influence_scores_file=str(influence_scores_file),
        output_file=str(output_file),
        top_pct=0.1
    )
    
    # Save summary
    summary_file = scores_dir / "pruning_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Pruning complete!")
    print("=" * 60)
    print(f"\nSummary:")
    print(f"  - Original: {summary['original_count']} examples")
    print(f"  - Pruned: {summary['pruned_count']} examples")
    print(f"  - Removed: {summary['removed_count']} examples ({summary['removal_percentage']:.1f}%)")


if __name__ == "__main__":
    main()
