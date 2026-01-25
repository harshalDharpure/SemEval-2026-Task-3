#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Update EXPANDED_EXPERIMENTS_RESULTS.md with completed experiment results
This script reads prediction files and calculates RMSE, then updates the results file
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime

def calculate_rmse(lang, exp_dir, data_structure):
    """Calculate RMSE for a completed experiment"""
    try:
        # Find prediction files
        if data_structure == 'language_specific':
            pred_dir = exp_dir / 'subtask_1'
        else:
            pred_dir = exp_dir / 'subtask_1'
        
        if not pred_dir.exists():
            return None
        
        # Convert predictions if needed
        converted_dir = pred_dir / '_converted'
        if not converted_dir.exists():
            # Run conversion
            subprocess.run([
                sys.executable, 'evaluation/convert_predictions_to_eval_format.py',
                str(pred_dir)
            ], capture_output=True)
        
        # Calculate RMSE
        test_dir = f"data/test_20/{lang}" if data_structure == 'language_specific' else "data/test_20"
        result = subprocess.run([
            sys.executable, 'evaluation/eval_task1.py',
            '--test_dir', test_dir,
            '--pred_dir', str(converted_dir) if converted_dir.exists() else str(pred_dir)
        ], capture_output=True, text=True)
        
        # Parse RMSE from output
        for line in result.stdout.split('\n'):
            if f"{lang} | rmse_avg=" in line:
                try:
                    rmse = float(line.split('rmse_avg=')[1].split()[0])
                    return rmse
                except:
                    pass
        
        return None
    except Exception as e:
        print(f"Error calculating RMSE for {exp_dir}: {e}")
        return None

def check_experiment_status():
    """Check status of all experiments and return results"""
    results = {
        'exp1_language_specific': {},
        'exp1_multilingual_shuffled': {},
        'exp3_language_specific': {},
        'exp3_multilingual_shuffled': {}
    }
    
    models = ['base', 'large', 'xl', 'mbert', 'mdeberta']
    languages = ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']
    
    # Check Exp1 language-specific
    for model in models:
        for lang in languages:
            exp_dir = Path(f"experiments/exp1_direct_finetune_{model}_language_specific_{lang}")
            if exp_dir.exists():
                preds = list(exp_dir.glob("**/pred_*.jsonl"))
                if preds:
                    rmse = calculate_rmse(lang, exp_dir, 'language_specific')
                    if model not in results['exp1_language_specific']:
                        results['exp1_language_specific'][model] = {}
                    results['exp1_language_specific'][model][lang] = {
                        'status': 'complete',
                        'rmse': rmse
                    }
                else:
                    if model not in results['exp1_language_specific']:
                        results['exp1_language_specific'][model] = {}
                    results['exp1_language_specific'][model][lang] = {
                        'status': 'running',
                        'rmse': None
                    }
    
    # Check Exp1 multilingual shuffled
    for model in models:
        exp_dir = Path(f"experiments/exp1_direct_finetune_{model}_multilingual_shuffled")
        if exp_dir.exists():
            preds = list(exp_dir.glob("**/pred_*.jsonl"))
            if preds:
                # For multilingual, calculate overall RMSE
                results['exp1_multilingual_shuffled'][model] = {
                    'status': 'complete',
                    'rmse': None  # Will calculate overall
                }
            else:
                results['exp1_multilingual_shuffled'][model] = {
                    'status': 'running',
                    'rmse': None
                }
    
    # Check Exp3 language-specific
    for model in models:
        for lang in languages:
            exp_dir = Path(f"experiments/exp3_va_finetuned_{model}_language_specific_{lang}")
            if exp_dir.exists():
                preds = list(exp_dir.glob("**/pred_*.jsonl"))
                if preds:
                    rmse = calculate_rmse(lang, exp_dir, 'language_specific')
                    if model not in results['exp3_language_specific']:
                        results['exp3_language_specific'][model] = {}
                    results['exp3_language_specific'][model][lang] = {
                        'status': 'complete',
                        'rmse': rmse
                    }
                else:
                    if model not in results['exp3_language_specific']:
                        results['exp3_language_specific'][model] = {}
                    results['exp3_language_specific'][model][lang] = {
                        'status': 'running',
                        'rmse': None
                    }
    
    # Check Exp3 multilingual shuffled
    for model in models:
        exp_dir = Path(f"experiments/exp3_va_finetuned_{model}_multilingual_shuffled")
        if exp_dir.exists():
            preds = list(exp_dir.glob("**/pred_*.jsonl"))
            if preds:
                results['exp3_multilingual_shuffled'][model] = {
                    'status': 'complete',
                    'rmse': None
                }
            else:
                results['exp3_multilingual_shuffled'][model] = {
                    'status': 'running',
                    'rmse': None
                }
    
    return results

def update_results_file(results):
    """Update EXPANDED_EXPERIMENTS_RESULTS.md with new results"""
    # This is a simplified version - in practice, you'd parse and update the markdown
    # For now, save results to JSON for reference
    results_file = 'experiments/expanded_results_data.json'
    with open(results_file, 'w') as f:
        json.dump({
            'last_updated': datetime.now().isoformat(),
            'results': results
        }, f, indent=2)
    
    print(f"Results saved to {results_file}")
    print("Update EXPANDED_EXPERIMENTS_RESULTS.md manually or use a markdown parser")

if __name__ == "__main__":
    print("Checking experiment status and calculating RMSE...")
    results = check_experiment_status()
    update_results_file(results)
    print("\nDone!")
