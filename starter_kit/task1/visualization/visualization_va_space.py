#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VA Space Visualization for Emotion Prediction Analysis

This script generates visualizations in the Valence-Arousal (VA) coordinate space:
1. VA space error matrix (2D heatmap showing errors per VA grid cell)
2. Prediction shift scatter plot (gold vs predicted with vectors)
3. Error density contour map (error hotspots in VA space)
4. VA quadrant analysis (error statistics per emotion quadrant)

Usage:
    # Single model visualization
    python visualization/visualization_va_space.py \
        -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
        -p experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl \
        -o visualization/va_space_plots \
        -n "VA-xlm-Roberta-base + Fine-tune"
    
    # Compare multiple models
    python visualization/visualization_va_space.py \
        -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
        -p pred1.jsonl pred2.jsonl pred3.jsonl \
        -n "Exp1" "Exp2" "Exp3" \
        -o visualization/va_space_plots
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Try to import matplotlib/seaborn, but provide fallback
try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import seaborn as sns
    from scipy import stats
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib/seaborn/scipy not available. Install with: pip install matplotlib seaborn scipy")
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
    """Extract gold records: (id, aspect, valence, arousal)"""
    gold = []
    for record in load_jsonl(gold_file):
        text_id = record.get("ID")
        aspect_list = record.get("Aspect_VA", []) or record.get("Quadruplet", [])
        for item in aspect_list:
            aspect = item.get("Aspect") or item.get("Category") or "UNKNOWN"
            va_str = item.get("VA", "")
            try:
                v, a = parse_va_string(va_str)
                if v is not None and a is not None:
                    gold.append((text_id, aspect, v, a))
            except Exception:
                continue
    return gold


def preds_from_file(pred_file):
    """Extract predictions: {(id, aspect): (valence, arousal)}.
    Supports both: (1) flat records with id, aspect, valence, arousal,
    (2) gold-like records with ID and Aspect_VA list of {Aspect, VA}."""
    preds = {}
    for record in load_jsonl(pred_file):
        id_ = record.get("id") or record.get("ID")
        aspect = record.get("aspect") or record.get("Aspect")
        v = record.get("valence")
        a = record.get("arousal")
        if v is not None and a is not None and id_ is not None and aspect is not None:
            preds[(id_, aspect)] = (float(v), float(a))
            continue
        # Gold-like format: ID + Aspect_VA list
        aspect_list = record.get("Aspect_VA", []) or record.get("Quadruplet", [])
        if id_ is None or not aspect_list:
            continue
        for item in aspect_list:
            asp = item.get("Aspect") or item.get("Category") or "UNKNOWN"
            va_str = item.get("VA", "")
            try:
                vv, aa = parse_va_string(va_str)
                if vv is not None and aa is not None:
                    preds[(id_, asp)] = (float(vv), float(aa))
            except Exception:
                continue
    return preds


def extract_va_pairs(gold_file, pred_file):
    """
    Extract matched gold and prediction pairs in VA space
    
    Returns:
        List of tuples: [(gold_v, gold_a, pred_v, pred_a, error), ...]
        where error is the Euclidean distance in VA space
    """
    gold = gold_records_from_file(gold_file)
    preds = preds_from_file(pred_file)
    
    pairs = []
    matched = 0
    missing = 0
    
    for text_id, aspect, gold_v, gold_a in gold:
        key = (text_id, aspect)
        if key in preds:
            pred_v, pred_a = preds[key]
            # Calculate Euclidean error in VA space
            error = np.sqrt((pred_v - gold_v)**2 + (pred_a - gold_a)**2)
            pairs.append((gold_v, gold_a, pred_v, pred_a, error))
            matched += 1
        else:
            missing += 1
    
    print(f"  Matched samples: {matched}")
    print(f"  Missing predictions: {missing}")
    
    return pairs


def bin_va_value(value, min_val=1.0, max_val=9.0, n_bins=9):
    """Bin a VA value into discrete grid cell (1-indexed)"""
    # Clamp to valid range
    value = max(min_val, min(max_val, value))
    # Convert to 0-indexed bin, then to 1-indexed
    bin_idx = int(np.floor((value - min_val) / (max_val - min_val) * n_bins))
    bin_idx = min(bin_idx, n_bins - 1)  # Ensure within bounds
    return bin_idx + 1  # Return 1-indexed (1-9)


def compute_va_space_error_matrix(pairs, n_bins=9, metric='rmse'):
    """
    Compute error matrix in VA coordinate space
    
    Args:
        pairs: List of (gold_v, gold_a, pred_v, pred_a, error) tuples
        n_bins: Number of bins per dimension (default 9 for 9x9 grid)
        metric: 'rmse', 'mse', or 'mean_error' (Euclidean distance)
    
    Returns:
        2D numpy array of shape (n_bins, n_bins) with errors per grid cell
    """
    # Initialize grid: rows = arousal, cols = valence
    grid_errors = defaultdict(list)
    
    for gold_v, gold_a, pred_v, pred_a, error in pairs:
        # Bin gold values (where errors occur)
        v_bin = bin_va_value(gold_v, n_bins=n_bins)
        a_bin = bin_va_value(gold_a, n_bins=n_bins)
        
        if metric == 'rmse':
            # Store squared errors for RMSE calculation
            v_error_sq = (pred_v - gold_v) ** 2
            a_error_sq = (pred_a - gold_a) ** 2
            grid_errors[(a_bin, v_bin)].append((v_error_sq, a_error_sq))
        elif metric == 'mse':
            v_error_sq = (pred_v - gold_v) ** 2
            a_error_sq = (pred_a - gold_a) ** 2
            grid_errors[(a_bin, v_bin)].append((v_error_sq, a_error_sq))
        else:  # mean_error (Euclidean)
            grid_errors[(a_bin, v_bin)].append(error)
    
    # Create error matrix
    error_matrix = np.full((n_bins, n_bins), np.nan)
    
    for (a_bin, v_bin), errors in grid_errors.items():
        if metric in ['rmse', 'mse']:
            # Calculate average RMSE/MSE per cell
            v_errors_sq = [e[0] for e in errors]
            a_errors_sq = [e[1] for e in errors]
            avg_error_sq = (np.mean(v_errors_sq) + np.mean(a_errors_sq)) / 2
            if metric == 'rmse':
                error_matrix[a_bin - 1, v_bin - 1] = np.sqrt(avg_error_sq)
            else:  # mse
                error_matrix[a_bin - 1, v_bin - 1] = avg_error_sq
        else:  # mean_error
            error_matrix[a_bin - 1, v_bin - 1] = np.mean(errors)
    
    return error_matrix


def plot_va_space_error_matrix(error_matrix, output_path=None, title=None, model_name=None):
    """
    Plot 2D heatmap of errors in VA coordinate space
    
    Args:
        error_matrix: 2D numpy array (arousal x valence)
        output_path: Path to save figure
        title: Custom title
        model_name: Model name for title
    """
    if not HAS_MATPLOTLIB:
        print("  ⚠️  matplotlib not available, skipping plot")
        return None
    
    if np.all(np.isnan(error_matrix)):
        print("  ⚠️  No data to plot")
        return None
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Create heatmap
    im = ax.imshow(error_matrix, cmap='YlOrRd', aspect='auto', origin='lower',
                   interpolation='nearest', vmin=0)
    
    # Set ticks and labels
    tick_positions = np.arange(9)
    tick_labels = [f"{i+1}" for i in range(9)]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Error (RMSE)', rotation=270, labelpad=20, fontsize=12, fontweight='bold')
    
    # Labels
    ax.set_xlabel('Valence (1-9)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Arousal (1-9)', fontsize=14, fontweight='bold')
    
    if title is None:
        title = 'Error Matrix in VA Coordinate Space'
        if model_name:
            title = f'{model_name} - {title}'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Add text annotations for non-NaN cells
    for i in range(9):
        for j in range(9):
            if not np.isnan(error_matrix[i, j]):
                text = ax.text(j, i, f'{error_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved VA space error matrix to: {output_path}")
    
    return fig


def plot_prediction_shifts(pairs, output_path=None, title=None, model_name=None, 
                          max_points=1000, alpha=0.6):
    """
    Plot prediction shifts: scatter plot with gold points and prediction points,
    connected by vectors showing the shift direction and magnitude
    
    Args:
        pairs: List of (gold_v, gold_a, pred_v, pred_a, error) tuples
        output_path: Path to save figure
        title: Custom title
        model_name: Model name for title
        max_points: Maximum number of points to plot (for performance)
        alpha: Transparency for points
    """
    if not HAS_MATPLOTLIB:
        print("  ⚠️  matplotlib not available, skipping plot")
        return None
    
    if not pairs:
        print("  ⚠️  No data to plot")
        return None
    
    # Sample points if too many
    if len(pairs) > max_points:
        indices = np.random.choice(len(pairs), max_points, replace=False)
        pairs = [pairs[i] for i in indices]
        print(f"  Sampling {max_points} points for visualization")
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Extract data
    gold_v = [p[0] for p in pairs]
    gold_a = [p[1] for p in pairs]
    pred_v = [p[2] for p in pairs]
    pred_a = [p[3] for p in pairs]
    errors = [p[4] for p in pairs]
    
    # Plot gold points
    scatter1 = ax.scatter(gold_v, gold_a, c='blue', marker='o', s=30, 
                         alpha=alpha, label='Gold', edgecolors='darkblue', linewidths=0.5)
    
    # Plot prediction points
    scatter2 = ax.scatter(pred_v, pred_a, c='red', marker='x', s=30, 
                         alpha=alpha, label='Predicted', linewidths=1.5)
    
    # Draw vectors from gold to predicted (sample for clarity)
    if len(pairs) <= 500:  # Only draw vectors if not too many points
        for gv, ga, pv, pa, err in pairs:
            ax.arrow(gv, ga, pv - gv, pa - ga, 
                    head_width=0.15, head_length=0.15, fc='gray', ec='gray',
                    alpha=0.3, length_includes_head=True, linewidth=0.5)
    
    # Color-code by error magnitude (alternative visualization)
    # Uncomment to use error-based coloring instead
    # scatter1 = ax.scatter(gold_v, gold_a, c=errors, cmap='YlOrRd', 
    #                      marker='o', s=30, alpha=alpha, label='Gold (error-coded)')
    # plt.colorbar(scatter1, ax=ax, label='Error Magnitude')
    
    # Set axis limits
    ax.set_xlim(0.5, 9.5)
    ax.set_ylim(0.5, 9.5)
    
    # Labels and title
    ax.set_xlabel('Valence (1-9)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Arousal (1-9)', fontsize=14, fontweight='bold')
    
    if title is None:
        title = 'Prediction Shifts in VA Space'
        if model_name:
            title = f'{model_name} - {title}'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add quadrant dividers
    ax.axvline(x=5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(y=5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Add quadrant labels
    ax.text(2.5, 7.5, 'Low V\nHigh A', ha='center', va='center', 
           fontsize=10, alpha=0.5, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    ax.text(7.5, 7.5, 'High V\nHigh A', ha='center', va='center', 
           fontsize=10, alpha=0.5, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
    ax.text(2.5, 2.5, 'Low V\nLow A', ha='center', va='center', 
           fontsize=10, alpha=0.5, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    ax.text(7.5, 2.5, 'High V\nLow A', ha='center', va='center', 
           fontsize=10, alpha=0.5, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))
    
    ax.legend(loc='upper right', fontsize=12)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved prediction shifts plot to: {output_path}")
    
    return fig


def plot_error_density_va_space(pairs, output_path=None, title=None, model_name=None):
    """
    Plot 2D error density contour map in VA space
    
    Args:
        pairs: List of (gold_v, gold_a, pred_v, pred_a, error) tuples
        output_path: Path to save figure
        title: Custom title
        model_name: Model name for title
    """
    if not HAS_MATPLOTLIB:
        print("  ⚠️  matplotlib not available, skipping plot")
        return None
    
    if not pairs:
        print("  ⚠️  No data to plot")
        return None
    
    # Extract gold positions and errors
    gold_v = np.array([p[0] for p in pairs])
    gold_a = np.array([p[1] for p in pairs])
    errors = np.array([p[4] for p in pairs])
    
    # Create 2D histogram of errors
    v_bins = np.linspace(1, 9, 20)
    a_bins = np.linspace(1, 9, 20)
    
    # Compute 2D histogram with error weights
    H, xedges, yedges = np.histogram2d(gold_v, gold_a, bins=[v_bins, a_bins], weights=errors)
    counts, _, _ = np.histogram2d(gold_v, gold_a, bins=[v_bins, a_bins])
    
    # Average error per bin (avoid division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        H_avg = np.divide(H, counts, out=np.zeros_like(H), where=counts!=0)
    
    # Create meshgrid for contour plot
    X, Y = np.meshgrid((xedges[:-1] + xedges[1:]) / 2, 
                       (yedges[:-1] + yedges[1:]) / 2)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Contour plot of error density
    contour = ax1.contourf(X, Y, H_avg, levels=20, cmap='YlOrRd')
    ax1.set_xlabel('Valence (1-9)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Arousal (1-9)', fontsize=12, fontweight='bold')
    ax1.set_title('Error Density (Average Error per VA Region)', fontsize=14, fontweight='bold')
    ax1.set_xlim(1, 9)
    ax1.set_ylim(1, 9)
    ax1.grid(True, alpha=0.3)
    plt.colorbar(contour, ax=ax1, label='Average Error')
    
    # Plot 2: 2D histogram of point density
    H_count, _, _ = np.histogram2d(gold_v, gold_a, bins=[v_bins, a_bins])
    im = ax2.imshow(H_count.T, extent=[1, 9, 1, 9], origin='lower', 
                   cmap='Blues', aspect='auto', interpolation='bilinear')
    ax2.set_xlabel('Valence (1-9)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Arousal (1-9)', fontsize=12, fontweight='bold')
    ax2.set_title('Data Point Density in VA Space', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    plt.colorbar(im, ax=ax2, label='Number of Points')
    
    if title is None:
        title = 'Error Density Analysis in VA Space'
        if model_name:
            title = f'{model_name} - {title}'
    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved error density plot to: {output_path}")
    
    return fig


def analyze_va_quadrants(pairs):
    """
    Analyze errors by VA quadrant
    
    Quadrants:
    - Q1: High Valence (V>5), High Arousal (A>5) - Happy/Excited
    - Q2: Low Valence (V<=5), High Arousal (A>5) - Angry/Fearful
    - Q3: Low Valence (V<=5), Low Arousal (A<=5) - Sad/Calm-negative
    - Q4: High Valence (V>5), Low Arousal (A<=5) - Content/Relaxed
    
    Returns:
        Dictionary with quadrant statistics
    """
    quadrants = {
        'Q1_HighV_HighA': [],  # V>5, A>5
        'Q2_LowV_HighA': [],   # V<=5, A>5
        'Q3_LowV_LowA': [],    # V<=5, A<=5
        'Q4_HighV_LowA': []    # V>5, A<=5
    }
    
    for gold_v, gold_a, pred_v, pred_a, error in pairs:
        # Determine quadrant based on gold values
        if gold_v > 5 and gold_a > 5:
            quadrants['Q1_HighV_HighA'].append((gold_v, gold_a, pred_v, pred_a, error))
        elif gold_v <= 5 and gold_a > 5:
            quadrants['Q2_LowV_HighA'].append((gold_v, gold_a, pred_v, pred_a, error))
        elif gold_v <= 5 and gold_a <= 5:
            quadrants['Q3_LowV_LowA'].append((gold_v, gold_a, pred_v, pred_a, error))
        else:  # gold_v > 5 and gold_a <= 5
            quadrants['Q4_HighV_LowA'].append((gold_v, gold_a, pred_v, pred_a, error))
    
    # Calculate statistics per quadrant
    stats_dict = {}
    for quad_name, quad_pairs in quadrants.items():
        if not quad_pairs:
            continue
        
        errors = [p[4] for p in quad_pairs]
        v_errors = [abs(p[2] - p[0]) for p in quad_pairs]  # |pred_v - gold_v|
        a_errors = [abs(p[3] - p[1]) for p in quad_pairs]  # |pred_a - gold_a|
        
        stats_dict[quad_name] = {
            'count': len(quad_pairs),
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'mean_v_error': np.mean(v_errors),
            'mean_a_error': np.mean(a_errors),
            'rmse_v': np.sqrt(np.mean([(p[2] - p[0])**2 for p in quad_pairs])),
            'rmse_a': np.sqrt(np.mean([(p[3] - p[1])**2 for p in quad_pairs])),
            'rmse_avg': (np.sqrt(np.mean([(p[2] - p[0])**2 for p in quad_pairs])) +
                        np.sqrt(np.mean([(p[3] - p[1])**2 for p in quad_pairs]))) / 2
        }
    
    return stats_dict


def plot_va_quadrant_analysis(stats_dict, output_path=None, title=None, model_name=None):
    """
    Plot quadrant analysis visualization
    
    Args:
        stats_dict: Dictionary from analyze_va_quadrants
        output_path: Path to save figure
        title: Custom title
        model_name: Model name for title
    """
    if not HAS_MATPLOTLIB:
        print("  ⚠️  matplotlib not available, skipping plot")
        return None
    
    if not stats_dict:
        print("  ⚠️  No quadrant data to plot")
        return None
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # Prepare data for plotting
    quad_names = ['Q1_HighV_HighA', 'Q2_LowV_HighA', 'Q3_LowV_LowA', 'Q4_HighV_LowA']
    quad_labels = ['Q1: High V\nHigh A\n(Happy/Excited)', 
                   'Q2: Low V\nHigh A\n(Angry/Fearful)',
                   'Q3: Low V\nLow A\n(Sad/Calm-neg)',
                   'Q4: High V\nLow A\n(Content/Relaxed)']
    
    # Extract metrics
    counts = [stats_dict.get(q, {}).get('count', 0) for q in quad_names]
    rmse_avg = [stats_dict.get(q, {}).get('rmse_avg', 0) for q in quad_names]
    rmse_v = [stats_dict.get(q, {}).get('rmse_v', 0) for q in quad_names]
    rmse_a = [stats_dict.get(q, {}).get('rmse_a', 0) for q in quad_names]
    mean_error = [stats_dict.get(q, {}).get('mean_error', 0) for q in quad_names]
    
    # Plot 1: Bar chart of RMSE by quadrant
    ax = axes[0, 0]
    x_pos = np.arange(len(quad_labels))
    width = 0.35
    ax.bar(x_pos - width/2, rmse_v, width, label='Valence RMSE', alpha=0.8, color='skyblue')
    ax.bar(x_pos + width/2, rmse_a, width, label='Arousal RMSE', alpha=0.8, color='lightcoral')
    ax.set_xlabel('VA Quadrant', fontsize=12, fontweight='bold')
    ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
    ax.set_title('RMSE by Quadrant', fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'Q{i+1}' for i in range(4)], rotation=0)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Average RMSE comparison
    ax = axes[0, 1]
    bars = ax.bar(range(len(quad_labels)), rmse_avg, alpha=0.7, 
                 color=['green', 'red', 'blue', 'orange'])
    ax.set_xlabel('VA Quadrant', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average RMSE', fontsize=12, fontweight='bold')
    ax.set_title('Average RMSE by Quadrant', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(quad_labels)))
    ax.set_xticklabels([f'Q{i+1}' for i in range(4)], rotation=0)
    ax.grid(True, alpha=0.3, axis='y')
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, rmse_avg)):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Sample count by quadrant
    ax = axes[1, 0]
    bars = ax.bar(range(len(quad_labels)), counts, alpha=0.7, 
                 color=['green', 'red', 'blue', 'orange'])
    ax.set_xlabel('VA Quadrant', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_title('Sample Distribution by Quadrant', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(quad_labels)))
    ax.set_xticklabels([f'Q{i+1}' for i in range(4)], rotation=0)
    ax.grid(True, alpha=0.3, axis='y')
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, counts)):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                   f'{int(val)}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Mean error (Euclidean distance) by quadrant
    ax = axes[1, 1]
    bars = ax.bar(range(len(quad_labels)), mean_error, alpha=0.7, 
                 color=['green', 'red', 'blue', 'orange'])
    ax.set_xlabel('VA Quadrant', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Error (Euclidean)', fontsize=12, fontweight='bold')
    ax.set_title('Mean Euclidean Error by Quadrant', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(quad_labels)))
    ax.set_xticklabels([f'Q{i+1}' for i in range(4)], rotation=0)
    ax.grid(True, alpha=0.3, axis='y')
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, mean_error)):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(mean_error)*0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
    
    if title is None:
        title = 'VA Quadrant Analysis'
        if model_name:
            title = f'{model_name} - {title}'
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"  ✅ Saved quadrant analysis to: {output_path}")
    
    return fig


def main():
    parser = argparse.ArgumentParser(
        description='Generate VA space visualizations for emotion prediction analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single model
  python visualization/visualization_va_space.py \\
      -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \\
      -p experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl \\
      -o visualization/va_space_plots \\
      -n "VA-xlm-Roberta-base + Fine-tune"
  
  # Compare multiple models
  python visualization/visualization_va_space.py \\
      -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \\
      -p pred1.jsonl pred2.jsonl pred3.jsonl \\
      -n "Exp1" "Exp2" "Exp3" \\
      -o visualization/va_space_plots
        """
    )
    
    parser.add_argument('-g', '--gold', required=True,
                        help='Path to gold standard JSONL file')
    parser.add_argument('-p', '--pred', nargs='+', required=True,
                        help='Path(s) to prediction JSONL file(s)')
    parser.add_argument('-n', '--names', nargs='+',
                        help='Model names for comparison (same order as --pred)')
    parser.add_argument('-o', '--output_dir', default='./visualization/va_space_plots',
                        help='Output directory for plots (default: ./visualization/va_space_plots)')
    parser.add_argument('--max_points', type=int, default=1000,
                        help='Maximum points for prediction shift plot (default: 1000)')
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
    
    # Process each prediction file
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
        
        # Extract VA pairs
        pairs = extract_va_pairs(str(gold_path), str(pred_path))
        
        if not pairs:
            print(f"  ⚠️  No matched pairs found")
            continue
        
        print(f"  Found {len(pairs)} matched pairs")
        
        # Generate visualizations
        if HAS_MATPLOTLIB:
            # 1. VA space error matrix
            print("\n  Generating VA space error matrix...")
            error_matrix = compute_va_space_error_matrix(pairs, metric='rmse')
            error_matrix_path = os.path.join(args.output_dir, 
                                           f"{model_name.replace(' ', '_').replace('/', '_')}_va_space_error_matrix.png")
            plot_va_space_error_matrix(error_matrix, output_path=error_matrix_path, model_name=model_name)
            
            # 2. Prediction shift scatter plot
            print("\n  Generating prediction shift scatter plot...")
            shifts_path = os.path.join(args.output_dir, 
                                      f"{model_name.replace(' ', '_').replace('/', '_')}_prediction_shifts.png")
            plot_prediction_shifts(pairs, output_path=shifts_path, model_name=model_name, 
                                  max_points=args.max_points)
            
            # 3. Error density contour map
            print("\n  Generating error density contour map...")
            density_path = os.path.join(args.output_dir, 
                                       f"{model_name.replace(' ', '_').replace('/', '_')}_error_density_va_space.png")
            plot_error_density_va_space(pairs, output_path=density_path, model_name=model_name)
            
            # 4. VA quadrant analysis
            print("\n  Generating VA quadrant analysis...")
            stats_dict = analyze_va_quadrants(pairs)
            quadrant_path = os.path.join(args.output_dir, 
                                        f"{model_name.replace(' ', '_').replace('/', '_')}_va_quadrant_analysis.png")
            plot_va_quadrant_analysis(stats_dict, output_path=quadrant_path, model_name=model_name)
            
            # Save quadrant statistics to CSV
            if stats_dict:
                stats_df = pd.DataFrame(stats_dict).T
                stats_df.index.name = 'Quadrant'
                csv_path = os.path.join(args.output_dir, 
                                       f"{model_name.replace(' ', '_').replace('/', '_')}_va_quadrant_stats.csv")
                stats_df.to_csv(csv_path)
                print(f"  ✅ Saved quadrant statistics to: {csv_path}")
            
            # Save error matrix to CSV
            if not np.all(np.isnan(error_matrix)):
                error_df = pd.DataFrame(error_matrix, 
                                       index=[f"Arousal_{i+1}" for i in range(9)],
                                       columns=[f"Valence_{i+1}" for i in range(9)])
                csv_path = os.path.join(args.output_dir, 
                                       f"{model_name.replace(' ', '_').replace('/', '_')}_va_space_error_matrix.csv")
                error_df.to_csv(csv_path)
                print(f"  ✅ Saved error matrix to: {csv_path}")
        else:
            print("  ⚠️  matplotlib not available - only CSV files will be generated")
        
        # Show plots if requested
        if args.show and HAS_MATPLOTLIB:
            plt.show()
    
    print(f"\n{'='*90}")
    print("✅ VA space visualization complete!")
    print(f"   All outputs saved to: {args.output_dir}")
    print(f"{'='*90}\n")


if __name__ == '__main__':
    main()
