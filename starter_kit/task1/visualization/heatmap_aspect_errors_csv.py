#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heatmap Data Export for MSE/RMSE by Aspect Category (CSV format)

This script generates CSV files with error data that can be visualized
in Excel, Google Sheets, or other tools if matplotlib is not available.

Usage:
    python visualization/heatmap_aspect_errors_csv.py \
        --test_dir data/test_20 \
        --pred_dir experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1 \
        --output_dir visualization/heatmaps_csv \
        --lang eng \
        --domain restaurant
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from evaluation.eval_task1 import load_jsonl, gold_records_from_file, preds_from_file


def calculate_aspect_errors(
    gold_file: str, pred_file: str
) -> dict:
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


def export_to_csv(
    aspect_errors: dict,
    output_file: str,
    metric: str = 'rmse',
    min_samples: int = 3
):
    """
    Export aspect errors to CSV format.
    
    Args:
        aspect_errors: Dictionary of aspect -> error metrics
        output_file: Path to save CSV file
        metric: 'mse' or 'rmse'
        min_samples: Minimum number of samples required
    """
    # Filter aspects with minimum samples
    filtered_errors = {
        k: v for k, v in aspect_errors.items()
        if v['count'] >= min_samples
    }
    
    if not filtered_errors:
        print(f"  ⚠️  No aspects with at least {min_samples} samples found")
        return False
    
    # Sort aspects by count (most frequent first)
    sorted_aspects = sorted(
        filtered_errors.items(),
        key=lambda x: x[1]['count'],
        reverse=True
    )
    
    # Write CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow(['Aspect Category', 'Sample Count', 
                        f'Valence {metric.upper()}', f'Arousal {metric.upper()}',
                        f'Average {metric.upper()}'])
        
        # Data rows
        for aspect, data in sorted_aspects:
            v_val = data[f'valence_{metric}']
            a_val = data[f'arousal_{metric}']
            avg_val = (v_val + a_val) / 2
            
            writer.writerow([
                aspect,
                data['count'],
                f'{v_val:.4f}',
                f'{a_val:.4f}',
                f'{avg_val:.4f}'
            ])
    
    print(f"  ✅ Exported CSV to: {output_file}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Export heatmap data as CSV for MSE/RMSE by aspect category'
    )
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Directory with gold test files (by language)')
    parser.add_argument('--pred_dir', type=str, required=True,
                        help='Directory with prediction files')
    parser.add_argument('--output_dir', type=str, default='visualization/heatmaps_csv',
                        help='Output directory for CSV files')
    parser.add_argument('--lang', type=str, default=None,
                        help='Specific language to analyze (if None, analyzes all)')
    parser.add_argument('--domain', type=str, default=None,
                        help='Specific domain to analyze (if None, analyzes all)')
    parser.add_argument('--metric', type=str, choices=['mse', 'rmse'], default='rmse',
                        help='Metric to export (MSE or RMSE)')
    parser.add_argument('--min_samples', type=int, default=3,
                        help='Minimum number of samples per aspect')
    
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
    
    success_count = 0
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
            
            # Convert predictions if needed
            converted_dir = pred_dir / "_converted"
            if not converted_dir.exists():
                print(f"  Converting predictions for {lang}/{domain}...")
                try:
                    result = subprocess.run([
                        sys.executable, 'evaluation/convert_predictions_to_eval_format.py',
                        str(pred_dir)
                    ], capture_output=True, timeout=60)
                except:
                    pass
            
            # Find prediction file (prefer converted format)
            pred_file_patterns = [
                converted_dir / f"pred_{lang}_{domain}.jsonl" if converted_dir.exists() else None,
                pred_dir / "_converted" / f"pred_{lang}_{domain}.jsonl",
                pred_dir / f"pred_{lang}_{domain}.jsonl"
            ]
            pred_file = None
            for pattern in pred_file_patterns:
                if pattern and pattern.exists():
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
                
                # Export to CSV
                output_file = Path(args.output_dir) / f"heatmap_{lang}_{domain}_{args.metric}.csv"
                
                if export_to_csv(
                    aspect_errors,
                    str(output_file),
                    metric=args.metric,
                    min_samples=args.min_samples
                ):
                    success_count += 1
                
            except Exception as e:
                print(f"  ❌ Error processing {lang}/{domain}: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\n✅ CSV export complete!")
    print(f"   Exported {success_count} CSV files")
    print(f"   Output directory: {args.output_dir}")
    print(f"\n💡 Tip: Import these CSV files into Excel/Google Sheets to create heatmaps!")


if __name__ == "__main__":
    main()
