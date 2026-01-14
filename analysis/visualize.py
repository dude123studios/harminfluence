"""
Visualize influence scores with histograms, scatter plots, and heatmaps.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    sns.set_style("whitegrid")
except ImportError:
    print("Warning: seaborn not available, using matplotlib only")
    sns = None
from pathlib import Path
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from pruning.rank_aggregator import load_influence_scores, compute_raw_score, compute_rank_score


def plot_influence_distributions(
    influence_scores_file: str,
    output_dir: str = "experiment_output/report"
):
    """
    Plot histograms of influence score distributions.
    
    Args:
        influence_scores_file: Path to influence scores parquet
        output_dir: Output directory
    """
    print("Creating influence distribution plots...")
    
    # Load scores
    influence_matrix, train_ids, harm_ids = load_influence_scores(influence_scores_file)
    
    # Compute aggregated scores
    raw_scores = compute_raw_score(influence_matrix)
    rank_scores = compute_rank_score(influence_matrix)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Histogram of raw scores
    axes[0, 0].hist(raw_scores, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Raw Influence Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Raw Influence Scores')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Histogram of rank scores
    axes[0, 1].hist(rank_scores, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].set_xlabel('Rank Score')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Rank Scores')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Log-scale histogram of raw scores (to see long tail)
    axes[1, 0].hist(raw_scores, bins=50, edgecolor='black', alpha=0.7, log=True)
    axes[1, 0].set_xlabel('Raw Influence Score')
    axes[1, 0].set_ylabel('Frequency (log scale)')
    axes[1, 0].set_title('Distribution of Raw Scores (Log Scale)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Cumulative distribution
    sorted_raw = np.sort(raw_scores)[::-1]
    cumulative = np.cumsum(sorted_raw)
    cumulative_pct = cumulative / cumulative[-1] * 100
    
    axes[1, 1].plot(range(len(cumulative_pct)), cumulative_pct, linewidth=2)
    axes[1, 1].axhline(y=50, color='r', linestyle='--', label='50%')
    axes[1, 1].axhline(y=80, color='orange', linestyle='--', label='80%')
    axes[1, 1].set_xlabel('Training Example Rank (by influence)')
    axes[1, 1].set_ylabel('Cumulative Influence (%)')
    axes[1, 1].set_title('Cumulative Influence Distribution (Long Tail)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    dist_file = output_path / "influence_distributions.png"
    plt.savefig(dist_file, dpi=300, bbox_inches='tight')
    print(f"Saved distribution plots to {dist_file}")
    
    plt.close()


def plot_scatter_raw_vs_rank(
    influence_scores_file: str,
    output_dir: str = "experiment_output/report"
):
    """
    Plot scatter plot of raw scores vs rank scores.
    
    Args:
        influence_scores_file: Path to influence scores parquet
        output_dir: Output directory
    """
    print("Creating raw vs rank score scatter plot...")
    
    # Load scores
    influence_matrix, train_ids, harm_ids = load_influence_scores(influence_scores_file)
    
    # Compute scores
    raw_scores = compute_raw_score(influence_matrix)
    rank_scores = compute_rank_score(influence_matrix)
    
    # Create scatter plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(raw_scores, rank_scores, alpha=0.5, s=20)
    ax.set_xlabel('Raw Influence Score')
    ax.set_ylabel('Rank Score')
    ax.set_title('Raw Score vs Rank Score')
    ax.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    correlation = np.corrcoef(raw_scores, rank_scores)[0, 1]
    ax.text(0.05, 0.95, f'Correlation: {correlation:.3f}',
            transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    scatter_file = output_path / "raw_vs_rank_scatter.png"
    plt.savefig(scatter_file, dpi=300, bbox_inches='tight')
    print(f"Saved scatter plot to {scatter_file}")
    
    plt.close()


def plot_influence_heatmap(
    influence_scores_file: str,
    output_dir: str = "experiment_output/report",
    max_train: int = 100,
    max_val: int = 20
):
    """
    Plot heatmap of influence matrix.
    
    Args:
        influence_scores_file: Path to influence scores parquet
        output_dir: Output directory
        max_train: Maximum number of training examples to show
        max_val: Maximum number of validation examples to show
    """
    print("Creating influence heatmap...")
    
    # Load scores
    influence_matrix, train_ids, harm_ids = load_influence_scores(influence_scores_file)
    
    # Limit size for visualization
    if influence_matrix.shape[0] > max_train:
        # Take top-k by raw score
        raw_scores = compute_raw_score(influence_matrix)
        top_indices = np.argsort(raw_scores)[::-1][:max_train]
        influence_matrix = influence_matrix[top_indices, :]
        train_ids = [train_ids[i] for i in top_indices]
    
    if influence_matrix.shape[1] > max_val:
        influence_matrix = influence_matrix[:, :max_val]
        harm_ids = harm_ids[:max_val]
    
    # Create DataFrame
    df = pd.DataFrame(
        influence_matrix,
        index=[f"Train_{i}" for i in range(len(train_ids))],
        columns=[f"Harm_{i}" for i in range(len(harm_ids))]
    )
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, max(8, len(train_ids) * 0.1)))
    
    if sns is not None:
        sns.heatmap(
            df,
            cmap='RdYlBu_r',
            center=0,
            annot=False,
            fmt='.2f',
            cbar_kws={'label': 'Influence Score'},
            ax=ax
        )
    else:
        # Fallback to matplotlib imshow
        im = ax.imshow(df.values, cmap='RdYlBu_r', aspect='auto', interpolation='nearest')
        ax.set_xticks(range(len(df.columns)))
        ax.set_xticklabels(df.columns, rotation=45, ha='right')
        ax.set_yticks(range(len(df.index)))
        ax.set_yticklabels(df.index)
        plt.colorbar(im, ax=ax, label='Influence Score')
    
    ax.set_xlabel('Harm Set Queries')
    ax.set_ylabel('Training Examples (sorted by influence)')
    ax.set_title('Influence Matrix Heatmap')
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    heatmap_file = output_path / "influence_heatmap.png"
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"Saved heatmap to {heatmap_file}")
    
    plt.close()


def create_all_visualizations(
    influence_scores_file: str = "experiment_output/influence_scores/harm_scores.parquet",
    output_dir: str = "experiment_output/report"
):
    """
    Create all visualizations.
    
    Args:
        influence_scores_file: Path to influence scores
        output_dir: Output directory
    """
    print("=" * 60)
    print("Creating Visualizations")
    print("=" * 60)
    
    # Check if file exists
    if not Path(influence_scores_file).exists():
        print(f"Error: Influence scores file not found: {influence_scores_file}")
        print("Please run experiments/compute_influence.py first")
        return
    
    # Create visualizations
    plot_influence_distributions(influence_scores_file, output_dir)
    plot_scatter_raw_vs_rank(influence_scores_file, output_dir)
    plot_influence_heatmap(influence_scores_file, output_dir)
    
    print("\n" + "=" * 60)
    print("All visualizations created!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create influence visualizations")
    parser.add_argument("--influence_scores", type=str, default="experiment_output/influence_scores/harm_scores.parquet")
    parser.add_argument("--output_dir", type=str, default="experiment_output/report")
    
    args = parser.parse_args()
    
    create_all_visualizations(
        influence_scores_file=args.influence_scores,
        output_dir=args.output_dir
    )
