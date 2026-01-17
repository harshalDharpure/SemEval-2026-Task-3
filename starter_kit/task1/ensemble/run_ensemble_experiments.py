#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run Ensemble Experiments
Tests different ensemble combinations and strategies
"""

import os
import sys
import json
import subprocess
import argparse
from datetime import datetime
import pandas as pd

# Add parent directory to path for evaluation script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
EXPERIMENTS_DIR = os.path.join(PARENT_DIR, 'experiments')
ENSEMBLE_DIR = os.path.join(BASE_DIR, 'results')
GOLD_DATA_DIR = os.path.join(PARENT_DIR, 'data', 'test_20')
LANGUAGES = ['eng', 'rus', 'ukr']
DOMAIN = 'restaurant'

# Model configurations
MODEL_CONFIGS = {
    'exp1_base': {
        'name': 'Exp1 (Base Model)',
        'dir': 'exp1_direct_finetune',
        'get_latest': True
    },
    'exp3_base': {
        'name': 'Exp3 (VA Pretrained + Fine-tuned, Base)',
        'dir': 'exp3_va_finetuned',
        'get_latest': True
    },
    'exp1_large': {
        'name': 'Exp1 (Large Model)',
        'dir': 'exp1_direct_finetune',
        'get_latest': True,
        'model_size': 'large'
    },
    'exp3_large': {
        'name': 'Exp3 (VA Pretrained + Fine-tuned, Large)',
        'dir': 'exp3_va_finetuned',
        'get_latest': True,
        'model_size': 'large'
    }
}

# Ensemble strategies to test
ENSEMBLE_STRATEGIES = [
    ('equal_avg', 'Equal Weight Average'),
    ('weighted_avg', 'Weighted Average (Exp3=0.7, Exp1=0.3)'),
    ('median', 'Median Ensemble'),
    ('best_model', 'Best Model Selection')
]


def get_latest_prediction_file(exp_dir: str, lang: str, domain: str) -> str:
    """Get the latest prediction file for a given experiment"""
    pred_dir = os.path.join(EXPERIMENTS_DIR, exp_dir, f'{lang}_{domain}', 'results')
    if not os.path.exists(pred_dir):
        return None
    
    pred_files = [f for f in os.listdir(pred_dir) if f.startswith('predictions_') and f.endswith('.jsonl')]
    if not pred_files:
        return None
    
    # Sort by modification time, get latest
    pred_files.sort(key=lambda x: os.path.getmtime(os.path.join(pred_dir, x)), reverse=True)
    return os.path.join(pred_dir, pred_files[0])


def get_model_rmse(exp_dir: str, lang: str, domain: str) -> float:
    """Get RMSE from model's result file"""
    results_dir = os.path.join(EXPERIMENTS_DIR, exp_dir, f'{lang}_{domain}', 'results')
    if not os.path.exists(results_dir):
        return None
    
    result_files = [f for f in os.listdir(results_dir) if f.endswith('_results_.json')]
    if not result_files:
        return None
    
    # Get latest result file
    result_files.sort(key=lambda x: os.path.getmtime(os.path.join(results_dir, x)), reverse=True)
    latest_result = os.path.join(results_dir, result_files[0])
    
    try:
        with open(latest_result, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get('best_rmse', data.get('final_best_rmse', None))
    except:
        return None


def evaluate_ensemble(pred_file: str, lang: str) -> dict:
    """Evaluate ensemble predictions using official evaluation script"""
    gold_file = os.path.join(GOLD_DATA_DIR, lang, f'{lang}_{DOMAIN}_train_alltasks_test_20.jsonl')
    
    if not os.path.exists(gold_file):
        print(f"Warning:  Gold file not found: {gold_file}")
        return None
    
    eval_script = os.path.join(PARENT_DIR, 'evaluation_script', 'metrics_subtask_1_2_3.py')
    
    try:
        result = subprocess.run(
            [sys.executable, eval_script, '-t', '1', '-g', gold_file, '-p', pred_file],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode != 0:
            print(f"Warning:  Evaluation failed: {result.stderr}")
            return None
        
        # Parse output
        output = result.stdout
        metrics = {}
        for line in output.split('\n'):
            if 'RMSE_VA:' in line:
                metrics['RMSE_VA'] = float(line.split('RMSE_VA:')[1].strip())
            elif 'PCC_V:' in line:
                metrics['PCC_V'] = float(line.split('PCC_V:')[1].strip())
            elif 'PCC_A:' in line:
                metrics['PCC_A'] = float(line.split('PCC_A:')[1].strip())
        
        return metrics
    except Exception as e:
        print(f"Warning:  Evaluation error: {e}")
        return None


def run_ensemble_experiment(models: list, strategy: str, lang: str, weights: list = None):
    """Run a single ensemble experiment"""
    print(f"\n{'='*60}")
    print(f"Ensemble: {', '.join(models)} | Strategy: {strategy} | Language: {lang}")
    print(f"{'='*60}")
    
    # Get prediction files
    pred_files = []
    model_names = []
    model_performances = []
    
    for model_key in models:
        config = MODEL_CONFIGS[model_key]
        pred_file = get_latest_prediction_file(config['dir'], lang, DOMAIN)
        
        if pred_file and os.path.exists(pred_file):
            pred_files.append(pred_file)
            model_names.append(config['name'])
            
            # Get model performance for best_model strategy
            rmse = get_model_rmse(config['dir'], lang, DOMAIN)
            model_performances.append(rmse if rmse else 1.0)
        else:
            print(f"Warning:  Warning: Prediction file not found for {config['name']}")
    
    if not pred_files:
        print(f"Error: No valid prediction files found for ensemble")
        return None
    
    # Prepare weights for weighted_avg
    if strategy == 'weighted_avg' and not weights:
        # Default: favor Exp3 models (better performance)
        weights = []
        for model_key in models:
            if 'exp3' in model_key:
                weights.append(0.7)
            else:
                weights.append(0.3)
        # Normalize
        total = sum(weights)
        weights = [w / total for w in weights]
    
    # Create output directory
    ensemble_name = '_'.join(models)
    output_dir = os.path.join(ENSEMBLE_DIR, f'{ensemble_name}_{strategy}', lang)
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, f'ensemble_{lang}_{DOMAIN}_{timestamp}.jsonl')
    
    # Build command
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, 'ensemble_combiner.py'),
        '--pred_files'
    ] + pred_files + [
        '--output_file', output_file,
        '--strategy', strategy,
        '--model_names'
    ] + model_names
    
    if weights:
        cmd.extend(['--weights'] + [str(w) for w in weights])
    
    if strategy == 'best_model' and model_performances:
        cmd.extend(['--model_performances'] + [str(p) for p in model_performances])
    
    # Run ensemble combination
    print(f"Running ensemble combination...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error: Ensemble combination failed: {result.stderr}")
        return None
    
    print(result.stdout)
    
    # Evaluate ensemble
    print(f"\nEvaluating ensemble predictions...")
    metrics = evaluate_ensemble(output_file, lang)
    
    if metrics:
        print(f" RMSE: {metrics.get('RMSE_VA', 'N/A'):.4f}")
        print(f"   PCC_V: {metrics.get('PCC_V', 'N/A'):.4f}")
        print(f"   PCC_A: {metrics.get('PCC_A', 'N/A'):.4f}")
        
        # Save metrics
        metrics_file = output_file.replace('.jsonl', '_metrics.json')
        metrics_data = {
            'ensemble': ensemble_name,
            'strategy': strategy,
            'language': lang,
            'domain': DOMAIN,
            'models': model_names,
            'metrics': metrics,
            'timestamp': timestamp
        }
        with open(metrics_file, 'w', encoding='utf-8') as f:
            json.dump(metrics_data, f, indent=2, ensure_ascii=False)
        
        return {
            'ensemble': ensemble_name,
            'strategy': strategy,
            'language': lang,
            'rmse': metrics.get('RMSE_VA'),
            'pcc_v': metrics.get('PCC_V'),
            'pcc_a': metrics.get('PCC_A'),
            'output_file': output_file,
            'metrics_file': metrics_file
        }
    else:
        print(f"Warning:  Evaluation failed")
        return None


def main():
    parser = argparse.ArgumentParser(description='Run ensemble experiments')
    parser.add_argument('--ensembles', nargs='+', 
                       choices=['exp1_exp3', 'base_large', 'all_models', 'custom'],
                       default=['exp1_exp3'],
                       help='Which ensemble combinations to test')
    parser.add_argument('--strategies', nargs='+',
                       choices=['equal_avg', 'weighted_avg', 'median', 'best_model', 'all'],
                       default=['all'],
                       help='Which ensemble strategies to test')
    parser.add_argument('--languages', nargs='+', default=LANGUAGES,
                       help='Languages to test')
    
    args = parser.parse_args()
    
    # Define ensemble combinations
    ensemble_combinations = {
        'exp1_exp3': ['exp1_base', 'exp3_base'],
        'base_large': ['exp3_base', 'exp3_large'],
        'all_models': ['exp1_base', 'exp3_base', 'exp1_large', 'exp3_large'],
        'custom': ['exp1_base', 'exp3_base']  # Can be customized
    }
    
    # Get strategies
    if 'all' in args.strategies:
        strategies = [s[0] for s in ENSEMBLE_STRATEGIES]
    else:
        strategies = args.strategies
    
    # Get ensembles
    if 'all_models' in args.ensembles:
        ensembles_to_test = ['exp1_exp3', 'base_large', 'all_models']
    else:
        ensembles_to_test = args.ensembles
    
    print("="*60)
    print("ENSEMBLE EXPERIMENTS")
    print("="*60)
    print(f"Ensembles: {ensembles_to_test}")
    print(f"Strategies: {strategies}")
    print(f"Languages: {args.languages}")
    print("="*60)
    
    all_results = []
    
    # Run experiments
    for ensemble_key in ensembles_to_test:
        if ensemble_key not in ensemble_combinations:
            print(f"Warning:  Unknown ensemble: {ensemble_key}")
            continue
        
        models = ensemble_combinations[ensemble_key]
        
        for strategy in strategies:
            for lang in args.languages:
                result = run_ensemble_experiment(models, strategy, lang)
                if result:
                    all_results.append(result)
    
    # Save summary
    if all_results:
        df = pd.DataFrame(all_results)
        summary_file = os.path.join(ENSEMBLE_DIR, 'ensemble_results_summary.csv')
        df.to_csv(summary_file, index=False)
        print(f"\n{'='*60}")
        print("ENSEMBLE EXPERIMENTS SUMMARY")
        print(f"{'='*60}")
        print(df.to_string(index=False))
        print(f"\n Summary saved to: {summary_file}")
        
        # Find best ensemble
        best = df.loc[df['rmse'].idxmin()]
        print(f"\n Best Ensemble:")
        print(f"   Combination: {best['ensemble']}")
        print(f"   Strategy: {best['strategy']}")
        print(f"   Language: {best['language']}")
        print(f"   RMSE: {best['rmse']:.4f}")
    
    print(f"\n{'='*60}")
    print(" All ensemble experiments completed!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
