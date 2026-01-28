#!/usr/bin/env python3
"""
Ensemble predictions from multiple models
Supports weighted average and voting methods
"""
import os
import json
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
import argparse

def load_predictions(pred_file):
    """Load predictions from JSONL file"""
    predictions = {}
    with open(pred_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                record_id = record['ID']
                aspect_va = []
                for item in record.get('Aspect_VA', []):
                    aspect = item['Aspect']
                    va_str = item['VA']
                    v, a = map(float, va_str.split('#'))
                    aspect_va.append((aspect, v, a))
                predictions[record_id] = aspect_va
    return predictions

def weighted_average_ensemble(predictions_list, weights):
    """Combine predictions using weighted average"""
    if len(predictions_list) != len(weights):
        raise ValueError("Number of predictions and weights must match")
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    # Get all record IDs
    all_ids = set()
    for preds in predictions_list:
        all_ids.update(preds.keys())
    
    ensemble_predictions = {}
    
    for record_id in all_ids:
        # Collect all predictions for this record
        aspect_predictions = defaultdict(list)
        
        for preds, weight in zip(predictions_list, weights):
            if record_id in preds:
                for aspect, v, a in preds[record_id]:
                    aspect_predictions[aspect].append((v, a, weight))
        
        # Average predictions for each aspect
        ensemble_aspects = []
        for aspect, va_list in aspect_predictions.items():
            if va_list:
                # Weighted average
                total_weight = sum(w for _, _, w in va_list)
                avg_v = sum(v * w for v, _, w in va_list) / total_weight
                avg_a = sum(a * w for _, a, w in va_list) / total_weight
                
                # Clamp to valid range
                avg_v = max(1.0, min(9.0, avg_v))
                avg_a = max(1.0, min(9.0, avg_a))
                
                ensemble_aspects.append((aspect, avg_v, avg_a))
        
        ensemble_predictions[record_id] = ensemble_aspects
    
    return ensemble_predictions

def save_predictions(predictions, output_file, test_file):
    """Save ensemble predictions in submission format"""
    # Load test file to get text and maintain order
    test_data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                test_data.append(json.loads(line))
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in test_data:
            record_id = record['ID']
            text = record.get('Text', '')
            
            aspect_va = []
            if record_id in predictions:
                for aspect, v, a in predictions[record_id]:
                    aspect_va.append({
                        'Aspect': aspect,
                        'VA': f"{v:.2f}#{a:.2f}"
                    })
            
            output_record = {
                'ID': record_id,
                'Text': text,
                'Aspect_VA': aspect_va
            }
            f.write(json.dumps(output_record, ensure_ascii=False) + '\n')

def main():
    parser = argparse.ArgumentParser(description='Ensemble predictions from multiple models')
    parser.add_argument('--pred_files', nargs='+', required=True, help='Prediction files to ensemble')
    parser.add_argument('--weights', nargs='+', type=float, help='Weights for each model (default: equal)')
    parser.add_argument('--test_file', type=str, required=True, help='Test file for reference')
    parser.add_argument('--output_file', type=str, required=True, help='Output ensemble predictions file')
    
    args = parser.parse_args()
    
    # Load predictions
    print("Loading predictions...")
    predictions_list = []
    for pred_file in args.pred_files:
        if not os.path.exists(pred_file):
            print(f"Warning: {pred_file} not found, skipping")
            continue
        preds = load_predictions(pred_file)
        predictions_list.append(preds)
        print(f"  Loaded {len(preds)} records from {pred_file}")
    
    if not predictions_list:
        print("Error: No valid prediction files found")
        return
    
    # Set weights
    if args.weights:
        weights = args.weights
        if len(weights) != len(predictions_list):
            print(f"Warning: Number of weights ({len(weights)}) != number of predictions ({len(predictions_list)})")
            weights = [1.0] * len(predictions_list)
    else:
        weights = [1.0] * len(predictions_list)
    
    print(f"\nEnsembling {len(predictions_list)} models with weights: {weights}")
    
    # Ensemble
    ensemble_preds = weighted_average_ensemble(predictions_list, weights)
    
    # Save
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    save_predictions(ensemble_preds, args.output_file, args.test_file)
    
    print(f"\nEnsemble predictions saved to: {args.output_file}")
    print(f"Total records: {len(ensemble_preds)}")

if __name__ == '__main__':
    main()
