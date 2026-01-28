#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heatmap Visualization for MSE/RMSE by Aspect Category

This script generates heatmap visualizations showing prediction errors (MSE/RMSE)
for different aspect categories across Valence and Arousal dimensions.

Usage:
    python visualization/heatmap_aspect_errors.py \
        --test_dir data/test_20 \
        --pred_dir experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1 \
        --output_dir visualization/heatmaps \
        --lang eng \
        --domain restaurant
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import mean_squared_error

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from evaluation.eval_task1 import load_jsonl, gold_records_from_file, preds_from_file


def calculate_aspect_errors(
    gold_file: str, pred_file: str
) -> Dict[str, Dict[str, float]]:
    """
    Calculate MSE and RMSE for each aspect category.
    
    Returns:
        Dictionary mapping aspect -> {'valence_mse': float, 'arousal_mse': float,
                                     'valence_rmse': float, 'arousal_rmse': float,
                                     'count': int}
    """
    gold = gold_records_from_file(gold_file)
    preds = preds_from_file(pred_file)
    
    # Group by aspect
    aspect_data = defaultdict(lambda: {'valence_true': [], 'valence_pred': [],
                                       'arousal_true': [], 'arousal_pred': []})
    
    for gid, aspect, gv, ga in gold:
        key = (gid, aspect)
        if key not in preds:
            continue
        pv, pa = preds[key]
        aspect_data[aspect]['valence_true'].append(gv)
        aspect_data[aspect]['valence_pred'].append(pv)
        aspect_data[aspect]['arousal_true'].append(ga)
        aspect_data[aspect]['arousal_pred'].append(pa)
    
    # Calculate errors for each aspect
    aspect_errors = {}
    for aspect, data in aspect_data.items():
        if len(data['valence_true']) == 0:
            continue
        
        v_mse = mean_squared_error(data['valence_true'], data['valence_pred'])
        a_mse = mean_squared_error(data['arousal_true'], data['arousal_pred'])
        v_rmse = np.sqrt(v_mse)
        a_rmse = np.sqrt(a_mse)
        
        aspect_errors[aspect] = {
            'valence_mse': v_mse,
            'arousal_mse': a_mse,
            'valence_rmse': v_rmse,
            'arousal_rmse': a_rmse,
            'count': len(data['valence_true'])
        }
    
    return aspect_errors


def create_heatmap(
    aspect_errors: Dict[str, Dict[str, float]],
    metric: str = 'rmse',
    dimension: str = 'both',
    output_file: str = None,
    title: str = None,
    min_samples: int = 3
):
    """
    Create heatmap visualization for aspect category errors.
    
    Args:
        aspect_errors: Dictionary of aspect -> error metrics
        metric: 'mse' or 'rmse'
        dimension: 'valence', 'arousal', or 'both'
        output_file: Path to save the figure
        title: Title for the plot
        min_samples: Minimum number of samples required for an aspect to be included
    """
    # Filter aspects with minimum samples
    filtered_errors = {
        k: v for k, v in aspect_errors.items()
        if v['count'] >= min_samples
    }
    
    if not filtered_errors:
        print(f"  ⚠️  No aspects with at least {min_samples} samples found")
        return
    
    # Sort aspects by count (most frequent first)
    sorted_aspects = sorted(
        filtered_errors.items(),
        key=lambda x: x[1]['count'],
        reverse=True
    )
    
    # Prepare data for heatmap
    if dimension == 'both':
        # Create matrix: rows = aspects, columns = [Valence, Arousal]
        aspects = [a[0] for a in sorted_aspects]
        valence_values = [a[1][f'valence_{metric}'] for a in sorted_aspects]
        arousal_values = [a[1][f'arousal_{metric}'] for a in sorted_aspects]
        
        data_matrix = np.array([valence_values, arousal_values]).T
        columns = ['Valence', 'Arousal']
        ylabel = 'Aspect Category'
        xlabel = 'Dimension'
        
    elif dimension == 'valence':
        aspects = [a[0] for a in sorted_aspects]
        values = [a[1][f'valence_{metric}'] for a in sorted_aspects]
        data_matrix = np.array(values).reshape(-1, 1)
        columns = ['Valence']
        ylabel = 'Aspect Category'
        xlabel = 'Dimension'
        
    else:  # arousal
        aspects = [a[0] for a in sorted_aspects]
        values = [a[1][f'arousal_{metric}'] for a in sorted_aspects]
        data_matrix = np.array(values).reshape(-1, 1)
        columns = ['Arousal']
        ylabel = 'Aspect Category'
        xlabel = 'Dimension'
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, max(8, len(aspects) * 0.4)))
    
    # Create heatmap
    sns.heatmap(
        data_matrix,
        xticklabels=columns,
        yticklabels=aspects,
        annot=True,
        fmt='.3f',
        cmap='YlOrRd',  # Yellow-Orange-Red colormap (higher = worse)
        cbar_kws={'label': f'{metric.upper()}'},
        ax=ax,
        linewidths=0.5,
        linecolor='gray'
    )
    
    # Set labels and title
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    else:
        metric_label = metric.upper()
        ax.set_title(f'{metric_label} by Aspect Category', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved heatmap to: {output_file}")
    else:
        plt.show()
    
    plt.close()


def create_comparison_heatmap(
    aspect_errors_list: List[Tuple[str, Dict[str, Dict[str, float]]]],
    metric: str = 'rmse',
    dimension: str = 'both',
    output_file: str = None,
    title: str = None,
    min_samples: int = 3
):
    """
    Create comparison heatmap across multiple experiments/models.
    
    Args:
        aspect_errors_list: List of (experiment_name, aspect_errors) tuples
        metric: 'mse' or 'rmse'
        dimension: 'valence', 'arousal', or 'both'
        output_file: Path to save the figure
        title: Title for the plot
        min_samples: Minimum number of samples required
    """
    # Get all aspects from all experiments
    all_aspects = set()
    for _, errors in aspect_errors_list:
        for aspect, data in errors.items():
            if data['count'] >= min_samples:
                all_aspects.add(aspect)
    
    if not all_aspects:
        print(f"  ⚠️  No aspects with at least {min_samples} samples found")
        return
    
    # Sort aspects by total count across all experiments
    aspect_counts = defaultdict(int)
    for _, errors in aspect_errors_list:
        for aspect in all_aspects:
            if aspect in errors:
                aspect_counts[aspect] += errors[aspect]['count']
    
    sorted_aspects = sorted(all_aspects, key=lambda x: aspect_counts[x], reverse=True)
    
    # Prepare data matrix
    if dimension == 'both':
        # Rows = aspects, Columns = [Exp1_Valence, Exp1_Arousal, Exp2_Valence, Exp2_Arousal, ...]
        columns = []
        data_rows = []
        
        for exp_name, errors in aspect_errors_list:
            columns.append(f'{exp_name}\nValence')
            columns.append(f'{exp_name}\nArousal')
            
            row_v = []
            row_a = []
            for aspect in sorted_aspects:
                if aspect in errors and errors[aspect]['count'] >= min_samples:
                    row_v.append(errors[aspect][f'valence_{metric}'])
                    row_a.append(errors[aspect][f'arousal_{metric}'])
                else:
                    row_v.append(np.nan)
                    row_a.append(np.nan)
            
            data_rows.append(row_v)
            data_rows.append(row_a)
        
        data_matrix = np.array(data_rows).T
        
    else:
        dim_key = dimension
        columns = [exp_name for exp_name, _ in aspect_errors_list]
        data_rows = []
        
        for aspect in sorted_aspects:
            row = []
            for _, errors in aspect_errors_list:
                if aspect in errors and errors[aspect]['count'] >= min_samples:
                    row.append(errors[aspect][f'{dim_key}_{metric}'])
                else:
                    row.append(np.nan)
            data_rows.append(row)
        
        data_matrix = np.array(data_rows)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(12, len(columns) * 2), max(8, len(sorted_aspects) * 0.4)))
    
    # Create heatmap
    sns.heatmap(
        data_matrix,
        xticklabels=columns,
        yticklabels=sorted_aspects,
        annot=True,
        fmt='.3f',
        cmap='YlOrRd',
        cbar_kws={'label': f'{metric.upper()}'},
        ax=ax,
        linewidths=0.5,
        linecolor='gray',
        mask=np.isnan(data_matrix)
    )
    
    # Set labels and title
    ax.set_xlabel('Experiment / Dimension', fontsize=12, fontweight='bold')
    ax.set_ylabel('Aspect Category', fontsize=12, fontweight='bold')
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    else:
        metric_label = metric.upper()
        ax.set_title(f'{metric_label} Comparison by Aspect Category', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved comparison heatmap to: {output_file}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Generate heatmap visualizations for MSE/RMSE by aspect category'
    )
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Directory with gold test files (by language)')
    parser.add_argument('--pred_dir', type=str, required=True,
                        help='Directory with prediction files')
    parser.add_argument('--output_dir', type=str, default='visualization/heatmaps',
                        help='Output directory for heatmaps')
    parser.add_argument('--lang', type=str, default=None,
                        help='Specific language to analyze (if None, analyzes all)')
    parser.add_argument('--domain', type=str, default=None,
                        help='Specific domain to analyze (if None, analyzes all)')
    parser.add_argument('--metric', type=str, choices=['mse', 'rmse'], default='rmse',
                        help='Metric to visualize (MSE or RMSE)')
    parser.add_argument('--dimension', type=str, choices=['valence', 'arousal', 'both'], default='both',
                        help='Dimension to visualize')
    parser.add_argument('--min_samples', type=int, default=3,
                        help='Minimum number of samples per aspect')
    parser.add_argument('--compare', action='store_true',
                        help='Compare multiple prediction directories (provide multiple --pred_dir)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find test and prediction files
    test_dir = Path(args.test_dir)
    pred_dir = Path(args.pred_dir)
    
    if not test_dir.exists():
        print(f"❌ Test directory not found: {test_dir}")
        return
    
    if not pred_dir.exists():
        print(f"❌ Prediction directory not found: {pred_dir}")
        return
    
    # Process each language/domain combination
    languages = [args.lang] if args.lang else ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']
    domains = [args.domain] if args.domain else ['restaurant', 'laptop', 'finance', 'hotel']
    
    for lang in languages:
        lang_test_dir = test_dir / lang
        if not lang_test_dir.exists():
            continue
        
        for domain in domains:
            # Find test file
            test_file_patterns = [
                lang_test_dir / f"{lang}_{domain}_train_alltasks_test_20.jsonl",
                lang_test_dir / f"{lang}_{domain}_train_task1_test_20.jsonl"
            ]
            test_file = None
            for pattern in test_file_patterns:
                if pattern.exists():
                    test_file = pattern
                    break
            
            if not test_file:
                continue
            
            # Find prediction file
            pred_file_patterns = [
                pred_dir / f"pred_{lang}_{domain}.jsonl",
                pred_dir / "_converted" / f"pred_{lang}_{domain}.jsonl"
            ]
            pred_file = None
            for pattern in pred_file_patterns:
                if pattern.exists():
                    pred_file = pattern
                    break
            
            if not pred_file:
                print(f"  ⚠️  No predictions found for {lang}/{domain}")
                continue
            
            print(f"\n📊 Processing {lang}/{domain}...")
            
            # Calculate aspect errors
            try:
                aspect_errors = calculate_aspect_errors(str(test_file), str(pred_file))
                
                if not aspect_errors:
                    print(f"  ⚠️  No aspect errors calculated")
                    continue
                
                print(f"  Found {len(aspect_errors)} aspects with errors")
                
                # Create heatmap
                output_file = Path(args.output_dir) / f"heatmap_{lang}_{domain}_{args.metric}_{args.dimension}.png"
                title = f"{args.metric.upper()} by Aspect Category - {lang.upper()}/{domain.capitalize()}"
                
                create_heatmap(
                    aspect_errors,
                    metric=args.metric,
                    dimension=args.dimension,
                    output_file=str(output_file),
                    title=title,
                    min_samples=args.min_samples
                )
                
            except Exception as e:
                print(f"  ❌ Error processing {lang}/{domain}: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\n✅ Heatmap generation complete!")
    print(f"   Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
