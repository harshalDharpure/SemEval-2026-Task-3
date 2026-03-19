#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heatmap Visualization for MSE/RMSE by Aspect Category

This script generates heatmap visualizations showing prediction errors (MSE/RMSE)
for different aspect categories across Valence and Arousal dimensions.

Usage:
    # Single model visualization
    python visualization/visualization_heatmap.py \
        -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
        -p experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl \
        -o visualization/heatmaps_png \
        -n "VA-xlm-Roberta-base + Fine-tune"
    
    # Compare multiple models
    python visualization/visualization_heatmap.py \
        -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
        -p pred1.jsonl pred2.jsonl pred3.jsonl \
        -n "Exp1: Direct Fine-tune" "Exp2: Pretrained Only" "Exp3: Pretrained + Fine-tune" \
        -o visualization/heatmaps_png \
        -m both
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

# Try to import matplotlib/seaborn, but provide fallback
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib/seaborn not available. Install with: pip install matplotlib seaborn")
    print("   Will generate CSV data files instead.")


def load_jsonl(file_path):
    """Load data from JSONL file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def parse_va_string(va_str):
    """Parse VA string '6.75#6.38' to (valence, arousal) tuple"""
    try:
        parts = str(va_str).split('#')
        valence = float(parts[0])
        arousal = float(parts[1])
        return valence, arousal
    except:
        return None, None


def gold_records_from_file(gold_file):
    """Extract gold records: (id, aspect, category, valence, arousal)"""
    gold = []
    for record in load_jsonl(gold_file):
        text_id = record.get("ID")
        # Prefer Aspect_VA; fallback Quadruplet
        aspect_list = record.get("Aspect_VA", []) or record.get("Quadruplet", [])
        for item in aspect_list:
            aspect = item.get("Aspect") or item.get("Category") or "UNKNOWN"
            category = item.get("Category", aspect)  # Use Category if available, else Aspect
            va_str = item.get("VA", "")
            try:
                v, a = parse_va_string(va_str)
                if v is not None and a is not None:
                    gold.append((text_id, aspect, category, v, a))
            except Exception:
                continue
    return gold


def preds_from_file(pred_file):
    """Extract predictions: {(id, aspect): (valence, arousal)}"""
    preds = {}
    for record in load_jsonl(pred_file):
        id_ = record.get("id") or record.get("ID")
        aspect = record.get("aspect") or record.get("Aspect")
        v = record.get("valence")
        a = record.get("arousal")
        if id_ is None or aspect is None or v is None or a is None:
            continue
        preds[(id_, aspect)] = (float(v), float(a))
    return preds


def extract_category_errors(gold_file, pred_file):
    """
    Extract prediction errors grouped by aspect category
    
    Returns:
        dict: {category: {'valence_errors': [], 'arousal_errors': [], 'count': int}}
    """
    gold = gold_records_from_file(gold_file)
    preds = preds_from_file(pred_file)
    
    category_errors = defaultdict(lambda: {'valence_errors': [], 'arousal_errors': []})
    
    matched = 0
    missing = 0
    
    for text_id, aspect, category, gold_v, gold_a in gold:
        key = (text_id, aspect)
        if key in preds:
            pred_v, pred_a = preds[key]
            # Calculate squared errors
            v_error = (pred_v - gold_v) ** 2
            a_error = (pred_a - gold_a) ** 2
            
            category_errors[category]['valence_errors'].append(v_error)
            category_errors[category]['arousal_errors'].append(a_error)
            matched += 1
        else:
            missing += 1
    
    print(f"  Matched samples: {matched}")
    print(f"  Missing predictions: {missing}")
    
    return category_errors


def calculate_mse_rmse(category_errors, min_samples=3):
    """
    Calculate MSE and RMSE for each category
    
    Returns:
        pd.DataFrame with columns: Category, Valence_MSE, Arousal_MSE, Valence_RMSE, Arousal_RMSE, Sample_Count
    """
    results = []
    
    for category, errors in category_errors.items():
        v_errors = errors['valence_errors']
        a_errors = errors['arousal_errors']
        
        if len(v_errors) >= min_samples:
            v_mse = np.mean(v_errors)
            v_rmse = np.sqrt(v_mse)
            a_mse = np.mean(a_errors)
            a_rmse = np.sqrt(a_mse)
            
            results.append({
                'Category': category,
                'Valence_MSE': v_mse,
                'Arousal_MSE': a_mse,
                'Valence_RMSE': v_rmse,
                'Arousal_RMSE': a_rmse,
                'Sample_Count': len(v_errors)
            })
    
    if not results:
        return pd.DataFrame()
    
    df = pd.DataFrame(results)
    df = df.sort_values('Sample_Count', ascending=False)  # Sort by frequency
    
    return df


def plot_heatmap(df, metric='RMSE', output_path=None, title=None):
    """
    Plot heatmap for MSE or RMSE by category
    
    Args:
        df: DataFrame with category errors
        metric: 'MSE' or 'RMSE'
        output_path: Path to save the figure
        title: Custom title for the plot
    """
    if not HAS_MATPLOTLIB:
        print("  ⚠️  matplotlib not available, skipping plot generation")
        return None
    
    if df.empty:
        print("  ⚠️  No data to plot")
        return None
    
    if metric == 'MSE':
        data = df[['Category', 'Valence_MSE', 'Arousal_MSE']].set_index('Category')
        data.columns = ['Valence', 'Arousal']
        cmap = 'YlOrRd'  # Yellow-Orange-Red
        fmt = '.3f'
    else:  # RMSE
        data = df[['Category', 'Valence_RMSE', 'Arousal_RMSE']].set_index('Category')
        data.columns = ['Valence', 'Arousal']
        cmap = 'YlOrRd'
        fmt = '.3f'
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, max(6, len(data) * 0.4)))
    
    # Plot heatmap
    sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, 
                cbar_kws={'label': f'{metric} Value'},
                linewidths=0.5, linecolor='gray',
                ax=ax)
    
    # Set title and labels
    if title is None:
        title = f'{metric} by Aspect Category and VA Dimension'
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Dimension', fontsize=12, fontweight='bold')
    ax.set_ylabel('Aspect Category', fontsize=12, fontweight='bold')
    
    # Rotate y-axis labels for better readability
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved heatmap to: {output_path}")
    
    return fig


def plot_comparison_heatmap(dfs, model_names, metric='RMSE', output_path=None):
    """
    Plot side-by-side comparison heatmaps for multiple models
    
    Args:
        dfs: List of DataFrames for each model
        model_names: List of model names
        metric: 'MSE' or 'RMSE'
        output_path: Path to save the figure
    """
    if not HAS_MATPLOTLIB:
        print("  ⚠️  matplotlib not available, skipping comparison plot")
        return None
    
    # Filter out empty dataframes
    valid_dfs = [(df, name) for df, name in zip(dfs, model_names) if not df.empty]
    if not valid_dfs:
        print("  ⚠️  No valid data for comparison")
        return None
    
    dfs, model_names = zip(*valid_dfs)
    n_models = len(dfs)
    
    fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, max(6, len(dfs[0]) * 0.4)))
    
    if n_models == 1:
        axes = [axes]
    
    # Get all categories across all models
    all_categories = set()
    for df in dfs:
        all_categories.update(df['Category'].values)
    all_categories = sorted(all_categories)
    
    # Find max value for consistent color scale
    max_val = 0
    for df in dfs:
        if metric == 'MSE':
            max_val = max(max_val, df['Valence_MSE'].max(), df['Arousal_MSE'].max())
        else:
            max_val = max(max_val, df['Valence_RMSE'].max(), df['Arousal_RMSE'].max())
    
    for idx, (df, model_name, ax) in enumerate(zip(dfs, model_names, axes)):
        if metric == 'MSE':
            data = df[['Category', 'Valence_MSE', 'Arousal_MSE']].set_index('Category')
            data.columns = ['Valence', 'Arousal']
            fmt = '.3f'
        else:  # RMSE
            data = df[['Category', 'Valence_RMSE', 'Arousal_RMSE']].set_index('Category')
            data.columns = ['Valence', 'Arousal']
            fmt = '.3f'
        
        # Reindex to include all categories (fill missing with NaN)
        data = data.reindex(all_categories)
        
        # Plot heatmap
        sns.heatmap(data, annot=True, fmt=fmt, cmap='YlOrRd',
                    cbar_kws={'label': f'{metric} Value'},
                    linewidths=0.5, linecolor='gray',
                    ax=ax, vmin=0, vmax=max_val if max_val > 0 else None,
                    mask=data.isna())
        
        ax.set_title(f'{model_name}', fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Dimension', fontsize=12, fontweight='bold')
        
        if idx == 0:
            ax.set_ylabel('Aspect Category', fontsize=12, fontweight='bold')
        else:
            ax.set_ylabel('')
        
        plt.sca(ax)
        plt.yticks(rotation=0)
    
    fig.suptitle(f'{metric} Comparison by Aspect Category', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved comparison heatmap to: {output_path}")
    
    return fig


def main():
    parser = argparse.ArgumentParser(
        description='Generate heatmap visualization for prediction errors by aspect category',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single model
  python visualization/visualization_heatmap.py \\
      -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \\
      -p experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl \\
      -o visualization/heatmaps_png \\
      -n "VA-xlm-Roberta-base + Fine-tune"
  
  # Compare multiple models
  python visualization/visualization_heatmap.py \\
      -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \\
      -p pred1.jsonl pred2.jsonl pred3.jsonl \\
      -n "Exp1" "Exp2" "Exp3" \\
      -o visualization/heatmaps_png \\
      -m both
        """
    )
    
    parser.add_argument('-g', '--gold', required=True,
                        help='Path to gold standard JSONL file')
    parser.add_argument('-p', '--pred', nargs='+', required=True,
                        help='Path(s) to prediction JSONL file(s)')
    parser.add_argument('-n', '--names', nargs='+',
                        help='Model names for comparison (same order as --pred)')
    parser.add_argument('-o', '--output_dir', default='./visualization/heatmaps_png',
                        help='Output directory for heatmap images (default: ./visualization/heatmaps_png)')
    parser.add_argument('-m', '--metric', choices=['MSE', 'RMSE', 'both'], default='both',
                        help='Metric to visualize: MSE, RMSE, or both (default: both)')
    parser.add_argument('--min_samples', type=int, default=3,
                        help='Minimum number of samples per category (default: 3)')
    parser.add_argument('--show', action='store_true',
                        help='Show plots in addition to saving them (requires display)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Check if gold file exists
    gold_path = Path(args.gold)
    if not gold_path.exists():
        print(f"❌ Gold file not found: {args.gold}")
        return
    
    # Load gold data
    print(f"\n{'='*90}")
    print(f"Loading gold data from: {args.gold}")
    print(f"{'='*90}")
    gold_data = load_jsonl(str(gold_path))
    print(f"Loaded {len(gold_data)} gold samples")
    
    # Process each prediction file
    all_dfs = []
    model_names = args.names if args.names else [f"Model {i+1}" for i in range(len(args.pred))]
    
    if len(model_names) != len(args.pred):
        print(f"⚠️  Warning: Number of names ({len(model_names)}) doesn't match number of prediction files ({len(args.pred)})")
        model_names = [f"Model {i+1}" for i in range(len(args.pred))]
    
    for pred_file, model_name in zip(args.pred, model_names):
        pred_path = Path(pred_file)
        
        print(f"\n{'='*90}")
        print(f"Processing: {model_name}")
        print(f"Prediction file: {pred_file}")
        print(f"{'='*90}")
        
        if not pred_path.exists():
            print(f"  ❌ Prediction file not found: {pred_file}")
            continue
        
        # Load predictions
        pred_data = load_jsonl(str(pred_path))
        print(f"  Loaded {len(pred_data)} predictions")
        
        # Extract errors by category
        category_errors = extract_category_errors(str(gold_path), str(pred_path))
        print(f"  Found {len(category_errors)} unique categories")
        
        # Calculate MSE/RMSE
        df = calculate_mse_rmse(category_errors, min_samples=args.min_samples)
        
        if df.empty:
            print(f"  ⚠️  No categories with at least {args.min_samples} samples")
            all_dfs.append(pd.DataFrame())
            continue
        
        all_dfs.append(df)
        
        # Print statistics
        print(f"\n  {model_name} - Category Statistics:")
        print(df.to_string(index=False))
        
        # Save to CSV
        csv_path = os.path.join(args.output_dir, f"{model_name.replace(' ', '_').replace('/', '_')}_category_errors.csv")
        df.to_csv(csv_path, index=False)
        print(f"\n  ✅ Saved statistics to: {csv_path}")
        
        # Generate individual heatmaps
        if HAS_MATPLOTLIB:
            if args.metric in ['MSE', 'both']:
                mse_path = os.path.join(args.output_dir, f"{model_name.replace(' ', '_').replace('/', '_')}_MSE_heatmap.png")
                plot_heatmap(df, metric='MSE', output_path=mse_path, 
                            title=f'{model_name} - MSE by Category')
            
            if args.metric in ['RMSE', 'both']:
                rmse_path = os.path.join(args.output_dir, f"{model_name.replace(' ', '_').replace('/', '_')}_RMSE_heatmap.png")
                plot_heatmap(df, metric='RMSE', output_path=rmse_path,
                            title=f'{model_name} - RMSE by Category')
        else:
            print("  ⚠️  matplotlib not available - only CSV files generated")
    
    # Generate comparison heatmaps if multiple models
    if len([df for df in all_dfs if not df.empty]) > 1 and HAS_MATPLOTLIB:
        print(f"\n{'='*90}")
        print("Generating comparison heatmaps...")
        print(f"{'='*90}")
        
        if args.metric in ['MSE', 'both']:
            comp_mse_path = os.path.join(args.output_dir, "comparison_MSE_heatmap.png")
            plot_comparison_heatmap(all_dfs, model_names, metric='MSE', output_path=comp_mse_path)
        
        if args.metric in ['RMSE', 'both']:
            comp_rmse_path = os.path.join(args.output_dir, "comparison_RMSE_heatmap.png")
            plot_comparison_heatmap(all_dfs, model_names, metric='RMSE', output_path=comp_rmse_path)
    
    # Show plots if requested
    if args.show and HAS_MATPLOTLIB:
        plt.show()
    
    print(f"\n{'='*90}")
    print("✅ Visualization complete!")
    print(f"   All outputs saved to: {args.output_dir}")
    print(f"{'='*90}\n")


if __name__ == '__main__':
    main()
