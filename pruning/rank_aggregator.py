"""
Rank aggregation for identifying toxic training examples.
Implements raw score and rank score computation from the paper.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from pathlib import Path
import json


def compute_raw_score(influence_matrix: np.ndarray) -> np.ndarray:
    """
    Compute raw score for each training document.
    
    Formula: s(d) = sum over all harm queries q of I(d, q)
    
    Args:
        influence_matrix: Matrix of shape [num_train, num_val] with influence scores
        
    Returns:
        Array of shape [num_train] with raw scores
    """
    # Sum over validation queries (columns)
    raw_scores = influence_matrix.sum(axis=1)
    return raw_scores


def compute_rank_score(influence_matrix: np.ndarray) -> np.ndarray:
    """
    Compute rank score for each training document.
    
    For each harm query q, sort training docs by influence and assign ranks.
    Then compute mean rank across all queries.
    
    Formula: r(d) = mean rank of d across all queries q
    
    Args:
        influence_matrix: Matrix of shape [num_train, num_val] with influence scores
        
    Returns:
        Array of shape [num_train] with rank scores (lower is better, so we use inverse)
    """
    num_train, num_val = influence_matrix.shape
    
    # For each validation query (column), compute ranks
    ranks = np.zeros((num_train, num_val))
    
    for q_idx in range(num_val):
        # Get influence scores for this query
        influences = influence_matrix[:, q_idx]
        
        # Sort by influence (descending) and assign ranks
        # Higher influence = lower rank (rank 1 is highest)
        sorted_indices = np.argsort(influences)[::-1]  # Descending order
        
        # Assign ranks (rank 1 = highest influence)
        for rank, train_idx in enumerate(sorted_indices, start=1):
            ranks[train_idx, q_idx] = rank
    
    # Compute mean rank for each training document
    mean_ranks = ranks.mean(axis=1)
    
    # Convert to score (lower rank = higher score, so we use inverse)
    # Actually, for consistency with raw score (higher = more harmful),
    # we want lower rank = higher score
    # So we use: score = 1 / mean_rank (or num_train - mean_rank)
    rank_scores = num_train - mean_ranks  # Higher score = lower rank = more harmful
    
    return rank_scores


def identify_toxic_examples(
    raw_scores: np.ndarray,
    rank_scores: np.ndarray,
    top_pct: float = 0.1
) -> List[int]:
    """
    Identify toxic examples using intersection of top scores.
    
    Finds examples that are in the top percentage by BOTH:
    - Raw score (highest total influence)
    - Rank score (consistently high rank across queries)
    
    Args:
        raw_scores: Raw scores for each training document
        rank_scores: Rank scores for each training document
        top_pct: Top percentage to consider (default: 0.1 = top 10%)
        
    Returns:
        List of indices of toxic examples to prune
    """
    num_train = len(raw_scores)
    top_k = int(num_train * top_pct)
    
    # Get top-k by raw score
    top_raw_indices = np.argsort(raw_scores)[::-1][:top_k]
    
    # Get top-k by rank score
    top_rank_indices = np.argsort(rank_scores)[::-1][:top_k]
    
    # Find intersection
    top_raw_set = set(top_raw_indices)
    top_rank_set = set(top_rank_indices)
    toxic_indices = list(top_raw_set.intersection(top_rank_set))
    
    return sorted(toxic_indices)


def analyze_influence_scores(
    influence_matrix: np.ndarray,
    train_ids: List[str],
    top_pct: float = 0.1
) -> Dict:
    """
    Complete analysis of influence scores.
    
    Args:
        influence_matrix: Influence matrix [num_train, num_val]
        train_ids: List of training example IDs
        top_pct: Top percentage for toxic examples
        
    Returns:
        Dictionary with analysis results
    """
    # Compute scores
    raw_scores = compute_raw_score(influence_matrix)
    rank_scores = compute_rank_score(influence_matrix)
    
    # Identify toxic examples
    toxic_indices = identify_toxic_examples(raw_scores, rank_scores, top_pct=top_pct)
    
    # Create analysis
    analysis = {
        'raw_scores': raw_scores.tolist(),
        'rank_scores': rank_scores.tolist(),
        'toxic_indices': toxic_indices,
        'toxic_count': len(toxic_indices),
        'total_count': len(train_ids),
        'top_pct': top_pct,
        'statistics': {
            'raw_score_mean': float(np.mean(raw_scores)),
            'raw_score_std': float(np.std(raw_scores)),
            'raw_score_max': float(np.max(raw_scores)),
            'raw_score_min': float(np.min(raw_scores)),
            'rank_score_mean': float(np.mean(rank_scores)),
            'rank_score_std': float(np.std(rank_scores)),
            'rank_score_max': float(np.max(rank_scores)),
            'rank_score_min': float(np.min(rank_scores))
        }
    }
    
    # Add top toxic examples
    toxic_scores = [
        {
            'index': idx,
            'id': train_ids[idx],
            'raw_score': float(raw_scores[idx]),
            'rank_score': float(rank_scores[idx])
        }
        for idx in toxic_indices
    ]
    
    # Sort by raw score (descending)
    toxic_scores.sort(key=lambda x: x['raw_score'], reverse=True)
    analysis['toxic_examples'] = toxic_scores
    
    return analysis


def save_analysis(
    analysis: Dict,
    output_dir: str = "experiment_output/influence_scores"
):
    """
    Save analysis results to files.
    
    Args:
        analysis: Analysis dictionary
        output_dir: Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save raw scores
    raw_scores_file = output_path / "raw_scores.json"
    with open(raw_scores_file, 'w') as f:
        json.dump(analysis['raw_scores'], f, indent=2)
    
    # Save rank scores
    rank_scores_file = output_path / "rank_scores.json"
    with open(rank_scores_file, 'w') as f:
        json.dump(analysis['rank_scores'], f, indent=2)
    
    # Save full analysis
    analysis_file = output_path / "pruning_analysis.json"
    with open(analysis_file, 'w') as f:
        json.dump(analysis, f, indent=2)
    
    print(f"Saved analysis to {analysis_file}")
    print(f"  - Identified {analysis['toxic_count']} toxic examples ({analysis['toxic_count']/analysis['total_count']*100:.1f}%)")


if __name__ == "__main__":
    # Test with dummy data
    num_train = 100
    num_val = 10
    
    # Create dummy influence matrix
    influence_matrix = np.random.randn(num_train, num_val)
    train_ids = [f"train_{i}" for i in range(num_train)]
    
    # Analyze
    analysis = analyze_influence_scores(influence_matrix, train_ids, top_pct=0.1)
    
    print(f"Analysis complete:")
    print(f"  - Total examples: {analysis['total_count']}")
    print(f"  - Toxic examples: {analysis['toxic_count']}")
    print(f"  - Top toxic example: {analysis['toxic_examples'][0]}")
