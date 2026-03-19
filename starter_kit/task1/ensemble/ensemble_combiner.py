#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ensemble Combiner for DimABSA Task 1
Combines predictions from multiple models using various strategies
"""

import json
import os
import argparse
from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np
from datetime import datetime


def load_predictions(pred_file: str) -> Dict:
    """Load predictions from JSONL file"""
    predictions = {}
    with open(pred_file, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line.strip())
            predictions[record['ID']] = record
    return predictions


def parse_va(va_str: str) -> Tuple[float, float]:
    """Parse VA string 'V#A' to (valence, arousal)"""
    v, a = map(float, va_str.split('#'))
    return v, a


def format_va(valence: float, arousal: float) -> str:
    """Format (valence, arousal) to 'V#A' string"""
    return f"{valence:.2f}#{arousal:.2f}"


def align_aspects(predictions_list: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Align aspects across multiple predictions for the same ID
    Returns: {ID: [list of aspect predictions from all models]}
    """
    aligned = defaultdict(lambda: defaultdict(list))
    
    for pred_dict in predictions_list:
        for record_id, record in pred_dict.items():
            for aspect_va in record.get('Aspect_VA', []):
                aspect = aspect_va['Aspect']
                aligned[record_id][aspect].append(parse_va(aspect_va['VA']))
    
    return aligned


def weighted_average_ensemble(va_list: List[Tuple[float, float]], 
                              weights: List[float] = None) -> Tuple[float, float]:
    """Weighted average of VA predictions"""
    if weights is None:
        weights = [1.0] * len(va_list)
    
    # Normalize weights
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]
    
    v_avg = sum(v * w for (v, a), w in zip(va_list, weights))
    a_avg = sum(a * w for (v, a), w in zip(va_list, weights))
    
    # Clamp to [1, 9]
    v_avg = max(1.0, min(9.0, v_avg))
    a_avg = max(1.0, min(9.0, a_avg))
    
    return v_avg, a_avg


def median_ensemble(va_list: List[Tuple[float, float]]) -> Tuple[float, float]:
    """Median of VA predictions"""
    if not va_list:
        return 5.0, 5.0
    
    v_list = [v for v, a in va_list]
    a_list = [a for v, a in va_list]
    
    v_median = np.median(v_list)
    a_median = np.median(a_list)
    
    # Clamp to [1, 9]
    v_median = max(1.0, min(9.0, v_median))
    a_median = max(1.0, min(9.0, a_median))
    
    return v_median, a_median


def best_model_ensemble(va_list: List[Tuple[float, float]], 
                        model_performances: List[float]) -> Tuple[float, float]:
    """Use prediction from best performing model"""
    if not model_performances:
        return weighted_average_ensemble(va_list)
    
    best_idx = np.argmin(model_performances)  # Lower RMSE is better
    return va_list[best_idx]


def combine_predictions(predictions_list: List[Dict],
                       strategy: str = 'weighted_avg',
                       weights: List[float] = None,
                       model_performances: List[float] = None) -> Dict:
    """
    Combine predictions from multiple models
    
    Args:
        predictions_list: List of prediction dictionaries
        strategy: 'weighted_avg', 'median', 'best_model', 'equal_avg'
        weights: Weights for each model (for weighted_avg)
        model_performances: RMSE scores for each model (for best_model)
    """
    aligned = align_aspects(predictions_list)
    
    # Get first prediction dict for structure
    first_pred = predictions_list[0]
    combined = {}
    
    for record_id, record in first_pred.items():
        combined_record = {
            'ID': record_id,
            'Text': record['Text'],
            'Aspect_VA': []
        }
        
        # Get all aspects for this record
        if record_id in aligned:
            for aspect, va_list in aligned[record_id].items():
                if not va_list:
                    continue
                
                # Combine VA predictions
                if strategy == 'weighted_avg':
                    v, a = weighted_average_ensemble(va_list, weights)
                elif strategy == 'equal_avg':
                    v, a = weighted_average_ensemble(va_list)
                elif strategy == 'median':
                    v, a = median_ensemble(va_list)
                elif strategy == 'best_model':
                    v, a = best_model_ensemble(va_list, model_performances)
                else:
                    raise ValueError(f"Unknown strategy: {strategy}")
                
                combined_record['Aspect_VA'].append({
                    'Aspect': aspect,
                    'VA': format_va(v, a)
                })
        
        combined[record_id] = combined_record
    
    return combined


def save_predictions(predictions: Dict, output_file: str):
    """Save predictions to JSONL file"""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for record_id in sorted(predictions.keys()):
            f.write(json.dumps(predictions[record_id], ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Combine predictions from multiple models')
    parser.add_argument('--pred_files', nargs='+', required=True,
                       help='Paths to prediction JSONL files from different models')
    parser.add_argument('--output_file', type=str, required=True,
                       help='Output file path for ensemble predictions')
    parser.add_argument('--strategy', type=str, default='weighted_avg',
                       choices=['weighted_avg', 'equal_avg', 'median', 'best_model'],
                       help='Ensemble strategy')
    parser.add_argument('--weights', nargs='+', type=float, default=None,
                       help='Weights for each model (for weighted_avg strategy)')
    parser.add_argument('--model_performances', nargs='+', type=float, default=None,
                       help='RMSE scores for each model (for best_model strategy)')
    parser.add_argument('--model_names', nargs='+', type=str, default=None,
                       help='Names of models (for logging)')
    
    args = parser.parse_args()
    
    # Load all predictions
    print(f"Loading predictions from {len(args.pred_files)} models...")
    predictions_list = []
    for pred_file in args.pred_files:
        if not os.path.exists(pred_file):
            print(f"Warning:  Warning: {pred_file} not found, skipping...")
            continue
        pred_dict = load_predictions(pred_file)
        predictions_list.append(pred_dict)
        print(f"   Loaded {len(pred_dict)} records from {os.path.basename(pred_file)}")
    
    if not predictions_list:
        print("Error: No valid prediction files found!")
        return
    
    # Validate weights
    if args.strategy == 'weighted_avg' and args.weights:
        if len(args.weights) != len(predictions_list):
            print(f"Warning:  Warning: Number of weights ({len(args.weights)}) doesn't match number of models ({len(predictions_list)})")
            print("   Using equal weights instead")
            args.weights = None
    
    # Combine predictions
    print(f"\nCombining predictions using '{args.strategy}' strategy...")
    combined = combine_predictions(
        predictions_list,
        strategy=args.strategy,
        weights=args.weights,
        model_performances=args.model_performances
    )
    
    # Save combined predictions
    save_predictions(combined, args.output_file)
    print(f" Saved ensemble predictions to: {args.output_file}")
    print(f"   Total records: {len(combined)}")
    
    # Save config
    config = {
        'strategy': args.strategy,
        'model_files': args.pred_files,
        'model_names': args.model_names or [os.path.basename(f) for f in args.pred_files],
        'weights': args.weights,
        'model_performances': args.model_performances,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'num_models': len(predictions_list),
        'num_records': len(combined)
    }
    
    config_file = args.output_file.replace('.jsonl', '_config.json')
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f" Saved ensemble config to: {config_file}")


if __name__ == '__main__':
    main()
