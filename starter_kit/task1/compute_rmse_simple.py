#!/usr/bin/env python3
"""Simple RMSE calculator for Experiment 2 predictions (no scipy needed)"""
import json
import sys
import math

def parse_va(va_str):
    """Parse VA string like '7.80#7.93' into (valence, arousal)"""
    try:
        v, a = va_str.split('#')
        return float(v), float(a)
    except:
        return None, None

def compute_rmse(gold_file, pred_file):
    """Compute RMSE between gold and predictions"""
    # Read gold data
    gold_data = {}
    with open(gold_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            record_id = data.get('ID')
            
            # Extract Aspect_VA from Quadruplet if needed
            aspect_va_list = data.get('Aspect_VA', [])
            if not aspect_va_list:
                # Try to extract from Quadruplet
                quadruplets = data.get('Quadruplet', [])
                aspect_va_list = []
                for quad in quadruplets:
                    aspect = quad.get('Aspect', '')
                    va = quad.get('VA', '')
                    if aspect and va and aspect != 'NULL':
                        aspect_va_list.append({'Aspect': aspect, 'VA': va})
            
            gold_data[record_id] = aspect_va_list
    
    # Read predictions
    pred_data = {}
    with open(pred_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            record_id = data.get('ID')
            aspect_va_list = data.get('Aspect_VA', [])
            pred_data[record_id] = aspect_va_list
    
    # Compute RMSE
    all_v_errors = []
    all_a_errors = []
    
    for record_id in gold_data:
        gold_aspects = gold_data.get(record_id, [])
        pred_aspects = pred_data.get(record_id, [])
        
        # Create aspect mapping
        gold_map = {}
        for item in gold_aspects:
            aspect = item.get('Aspect', '').lower()
            va = item.get('VA', '')
            if aspect and va:
                gold_map[aspect] = va
        
        pred_map = {}
        for item in pred_aspects:
            aspect = item.get('Aspect', '').lower()
            va = item.get('VA', '')
            if aspect and va:
                pred_map[aspect] = va
        
        # Match aspects and compute errors
        matched_aspects = set(gold_map.keys()) & set(pred_map.keys())
        
        for aspect in matched_aspects:
            gold_v, gold_a = parse_va(gold_map[aspect])
            pred_v, pred_a = parse_va(pred_map[aspect])
            
            if gold_v is not None and pred_v is not None:
                all_v_errors.append((gold_v - pred_v) ** 2)
            if gold_a is not None and pred_a is not None:
                all_a_errors.append((gold_a - pred_a) ** 2)
    
    # Compute RMSE
    if len(all_v_errors) == 0:
        return None, None, None
    
    mse_v = sum(all_v_errors) / len(all_v_errors)
    mse_a = sum(all_a_errors) / len(all_a_errors)
    rmse_v = math.sqrt(mse_v)
    rmse_a = math.sqrt(mse_a)
    rmse_va = (rmse_v + rmse_a) / 2
    
    return rmse_va, rmse_v, rmse_a

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python3 compute_rmse_simple.py <gold_file> <pred_file>")
        sys.exit(1)
    
    gold_file = sys.argv[1]
    pred_file = sys.argv[2]
    
    rmse_va, rmse_v, rmse_a = compute_rmse(gold_file, pred_file)
    
    if rmse_va is None:
        print("Error: No matching aspects found or empty predictions")
        sys.exit(1)
    
    print(f"RMSE_VA: {rmse_va:.4f}")
    print(f"RMSE_V: {rmse_v:.4f}")
    print(f"RMSE_A: {rmse_a:.4f}")
