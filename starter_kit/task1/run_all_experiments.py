#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run All Experiments Script
Implements the 4 experiments from the experiment table:
1. xlm-Roberta Fine-tuned in 80% train data for language XX
2. VA-xlm-Roberta (pretrained, no fine-tuning)
3. VA-xlm-Roberta + Fine-tune in 80% train data for language XX
4. Submission (best model selection)
"""

import os
import sys
import json
import subprocess
import pandas as pd
from datetime import datetime
import argparse

# Configuration
LANGUAGES = ['eng', 'rus', 'ukr']  # Add more languages as needed
DOMAINS = ['restaurant']  # Can add 'laptop' if needed
MODEL_NAME = 'xlm-roberta-base'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'train_80')
TEST_DATA_DIR = os.path.join(BASE_DIR, 'data', 'test_20')
PRETRAIN_DIR = os.path.join(BASE_DIR, 'pretraining', 'models')
EXPERIMENTS_DIR = os.path.join(BASE_DIR, 'experiments')
RESULTS_TABLE = os.path.join(EXPERIMENTS_DIR, 'experiment_results.csv')

def create_directories():
    """Create necessary directories"""
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(EXPERIMENTS_DIR, 'exp1_direct_finetune'), exist_ok=True)
    os.makedirs(os.path.join(EXPERIMENTS_DIR, 'exp2_va_pretrained'), exist_ok=True)
    os.makedirs(os.path.join(EXPERIMENTS_DIR, 'exp3_va_finetuned'), exist_ok=True)
    os.makedirs(os.path.join(EXPERIMENTS_DIR, 'submission'), exist_ok=True)

def run_experiment_1(lang, domain, model_name=MODEL_NAME):
    """
    Experiment 1: xlm-Roberta Fine-tuned in 80% train data for language XX
    Direct fine-tuning without pretraining
    """
    print(f"\n{'='*60}")
    print(f"EXPERIMENT 1: Direct Fine-tuning ({lang}_{domain})")
    print(f"{'='*60}")
    
    output_dir = os.path.join(EXPERIMENTS_DIR, 'exp1_direct_finetune', f'{lang}_{domain}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Run fine-tuning without pretrained model (use base model)
    cmd = [
        sys.executable, 'finetuning/finetune.py',
        '--pretrained_model_dir', 'NONE',  # No pretraining
        '--data_dir', DATA_DIR,
        '--test_data_dir', TEST_DATA_DIR,
        '--output_dir', output_dir,
        '--lang', lang,
        '--domains', domain,
        '--model_name', model_name
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        # Load results
        results_file = os.path.join(output_dir, 'results', f'finetune_{lang}_{domain}_results_*.json')
        return {'status': 'success', 'output_dir': output_dir}
    else:
        print(f"Error: {result.stderr}")
        return {'status': 'failed', 'error': result.stderr}

def run_experiment_2(lang, domain, model_name=MODEL_NAME):
    """
    Experiment 2: VA-xlm-Roberta (pretrained, no fine-tuning)
    Use pretrained VA model directly without language-specific fine-tuning
    """
    print(f"\n{'='*60}")
    print(f"EXPERIMENT 2: VA-xlm-Roberta Pretrained ({lang}_{domain})")
    print(f"{'='*60}")
    
    output_dir = os.path.join(EXPERIMENTS_DIR, 'exp2_va_pretrained', f'{lang}_{domain}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if pretrained model exists
    pretrained_model = os.path.join(PRETRAIN_DIR, 'va_roberta_multilingual_best.pth')
    if not os.path.exists(pretrained_model):
        print(f"Warning:  Pretrained model not found: {pretrained_model}")
        print("   Run pretraining first!")
        return {'status': 'failed', 'error': 'Pretrained model not found'}
    
    # Use pretrained model for inference only (no fine-tuning)
    # We'll create a modified script that loads pretrained model and evaluates
    cmd = [
        sys.executable, 'finetuning/finetune.py',
        '--pretrained_model_dir', PRETRAIN_DIR,
        '--data_dir', DATA_DIR,
        '--test_data_dir', TEST_DATA_DIR,
        '--output_dir', output_dir,
        '--lang', lang,
        '--domains', domain,
        '--model_name', model_name,
        '--skip_training'  # Only inference
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        return {'status': 'success', 'output_dir': output_dir}
    else:
        print(f"Error: {result.stderr}")
        return {'status': 'failed', 'error': result.stderr}

def run_experiment_3(lang, domain, model_name=MODEL_NAME):
    """
    Experiment 3: VA-xlm-Roberta + Fine-tune in 80% train data for language XX
    This is the current approach: pretraining + language-specific fine-tuning
    """
    print(f"\n{'='*60}")
    print(f"EXPERIMENT 3: VA-xlm-Roberta + Fine-tuning ({lang}_{domain})")
    print(f"{'='*60}")
    
    output_dir = os.path.join(EXPERIMENTS_DIR, 'exp3_va_finetuned', f'{lang}_{domain}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if pretrained model exists
    pretrained_model = os.path.join(PRETRAIN_DIR, 'va_roberta_multilingual_best.pth')
    if not os.path.exists(pretrained_model):
        print(f"Warning:  Pretrained model not found: {pretrained_model}")
        print("   Run pretraining first!")
        return {'status': 'failed', 'error': 'Pretrained model not found'}
    
    # Run fine-tuning with pretrained model
    cmd = [
        sys.executable, 'finetuning/finetune.py',
        '--pretrained_model_dir', PRETRAIN_DIR,
        '--data_dir', DATA_DIR,
        '--test_data_dir', TEST_DATA_DIR,
        '--output_dir', output_dir,
        '--lang', lang,
        '--domains', domain,
        '--model_name', model_name
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        return {'status': 'success', 'output_dir': output_dir}
    else:
        print(f"Error: {result.stderr}")
        return {'status': 'failed', 'error': result.stderr}

def evaluate_predictions(pred_file, gold_file):
    """Evaluate predictions using official evaluation script"""
    eval_script = os.path.join(BASE_DIR, 'evaluation_script', 'metrics_subtask_1_2_3.py')
    
    if not os.path.exists(eval_script):
        print(f"Warning:  Evaluation script not found: {eval_script}")
        return None
    
    if not os.path.exists(pred_file) or not os.path.exists(gold_file):
        return None
    
    cmd = [
        sys.executable, eval_script,
        '--pred_data_path', pred_file,
        '--gold_data_path', gold_file,
        '--task', '1'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode == 0:
        # Parse RMSE from output
        output = result.stdout
        import re
        # Look for RMSE_VA in output
        rmse_match = re.search(r"'RMSE_VA':\s*([\d.]+)", output)
        pcc_v_match = re.search(r"'PCC_V':\s*([\d.]+)", output)
        pcc_a_match = re.search(r"'PCC_A':\s*([\d.]+)", output)
        
        return {
            'rmse_va': float(rmse_match.group(1)) if rmse_match else None,
            'pcc_v': float(pcc_v_match.group(1)) if pcc_v_match else None,
            'pcc_a': float(pcc_a_match.group(1)) if pcc_a_match else None,
            'raw_output': output
        }
    else:
        return None

def collect_results():
    """Collect all experiment results and create comparison table"""
    results = []
    
    for lang in LANGUAGES:
        for domain in DOMAINS:
            # Experiment 1
            exp1_dir = os.path.join(EXPERIMENTS_DIR, 'exp1_direct_finetune', f'{lang}_{domain}')
            exp1_result = get_result_from_dir(exp1_dir, lang, domain, 'exp1')
            if exp1_result:
                results.append(exp1_result)
            
            # Experiment 2
            exp2_dir = os.path.join(EXPERIMENTS_DIR, 'exp2_va_pretrained', f'{lang}_{domain}')
            exp2_result = get_result_from_dir(exp2_dir, lang, domain, 'exp2')
            if exp2_result:
                results.append(exp2_result)
            
            # Experiment 3
            exp3_dir = os.path.join(EXPERIMENTS_DIR, 'exp3_va_finetuned', f'{lang}_{domain}')
            exp3_result = get_result_from_dir(exp3_dir, lang, domain, 'exp3')
            if exp3_result:
                results.append(exp3_result)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    df.to_csv(RESULTS_TABLE, index=False)
    print(f"\n Results table saved: {RESULTS_TABLE}")
    return df

def get_result_from_dir(exp_dir, lang, domain, exp_type):
    """Extract results from experiment directory"""
    import glob
    results_dir = os.path.join(exp_dir, 'results')
    if not os.path.exists(results_dir):
        return None
    
    # Find latest results JSON
    json_files = glob.glob(os.path.join(results_dir, f'finetune_{lang}_{domain}_results_*.json'))
    if not json_files:
        return None
    
    latest_json = max(json_files, key=os.path.getctime)
    
    try:
        with open(latest_json, 'r') as f:
            data = json.load(f)
    except:
        return None
    
    # Find prediction file (check both results dir and subtask_1 dir)
    pred_files = glob.glob(os.path.join(results_dir, f'predictions_{lang}_{domain}_*.jsonl'))
    if not pred_files:
        pred_files = glob.glob(os.path.join(exp_dir, 'subtask_1', f'pred_{lang}_{domain}.jsonl'))
    
    pred_file = max(pred_files, key=os.path.getctime) if pred_files else None
    
    # Evaluate if gold file exists
    gold_file = os.path.join(TEST_DATA_DIR, lang, f'{lang}_{domain}_train_alltasks_test_20.jsonl')
    eval_result = None
    if pred_file and os.path.exists(gold_file):
        eval_result = evaluate_predictions(pred_file, gold_file)
    
    return {
        'experiment': exp_type,
        'model': get_model_name(exp_type),
        'size': 'base',
        'language': lang,
        'domain': domain,
        'data': '20%',
        'best_rmse': data.get('best_rmse', data.get('final_best_rmse', 'N/A')),
        'eval_rmse_va': eval_result.get('rmse_va', 'N/A') if eval_result else 'N/A',
        'eval_pcc_v': eval_result.get('pcc_v', 'N/A') if eval_result else 'N/A',
        'eval_pcc_a': eval_result.get('pcc_a', 'N/A') if eval_result else 'N/A',
        'best_epoch': data.get('best_epoch', 'N/A'),
        'output_dir': exp_dir,
        'pred_file': pred_file
    }

def get_model_name(exp_type):
    """Get model name for experiment type"""
    names = {
        'exp1': 'xlm-Roberta Fine-tuned in 80% train data',
        'exp2': 'VA-xlm-Roberta',
        'exp3': 'VA-xlm-Roberta + Fine-tune in 80% train data'
    }
    return names.get(exp_type, 'Unknown')

def select_best_model(df):
    """Select best model for submission"""
    if df.empty:
        print("No results to select from!")
        return None
    
    # Group by language and find best RMSE
    best_models = []
    for lang in LANGUAGES:
        lang_df = df[df['language'] == lang].copy()
        if not lang_df.empty:
            # Filter out N/A values and convert to float
            lang_df['eval_rmse_va'] = lang_df['eval_rmse_va'].replace('N/A', None)
            valid_df = lang_df[lang_df['eval_rmse_va'].notna()]
            
            if not valid_df.empty:
                # Find minimum RMSE (lower is better)
                valid_df['eval_rmse_va'] = valid_df['eval_rmse_va'].astype(float)
                best_idx = valid_df['eval_rmse_va'].idxmin()
                best = valid_df.loc[best_idx]
                best_models.append(best.to_dict())
                print(f"  Best for {lang}: {best['model']} (RMSE: {best['eval_rmse_va']:.4f})")
            else:
                print(f"  Warning:  No valid results for {lang}")
    
    # Save best models
    submission_dir = os.path.join(EXPERIMENTS_DIR, 'submission')
    os.makedirs(submission_dir, exist_ok=True)
    
    submission_file = os.path.join(submission_dir, 'best_models.json')
    with open(submission_file, 'w') as f:
        json.dump(best_models, f, indent=2)
    
    # Also create a summary table
    if best_models:
        best_df = pd.DataFrame(best_models)
        best_table = os.path.join(submission_dir, 'best_models_table.csv')
        best_df.to_csv(best_table, index=False)
        print(f"\n Best models selected and saved:")
        print(f"  - JSON: {submission_file}")
        print(f"  - CSV: {best_table}")
    
    return best_models

def main():
    parser = argparse.ArgumentParser(description='Run all experiments')
    parser.add_argument('--skip_pretraining', action='store_true', help='Skip pretraining step')
    parser.add_argument('--experiments', nargs='+', choices=['1', '2', '3', 'all'], 
                       default=['all'], help='Which experiments to run')
    parser.add_argument('--languages', nargs='+', default=LANGUAGES, help='Languages to run')
    parser.add_argument('--domains', nargs='+', default=DOMAINS, help='Domains to run')
    parser.add_argument('--model_name', type=str, default=MODEL_NAME, help='Model name (e.g., xlm-roberta-base, xlm-roberta-large)')
    
    args = parser.parse_args()
    
    # Update MODEL_NAME with command line argument
    model_name = args.model_name
    
    create_directories()
    
    # Step 0: Pretraining (if needed)
    if not args.skip_pretraining and ('2' in args.experiments or '3' in args.experiments or 'all' in args.experiments):
        print("\n" + "="*60)
        print("STEP 0: Multilingual Pretraining")
        print("="*60)
        pretrained_model = os.path.join(PRETRAIN_DIR, 'va_roberta_multilingual_best.pth')
        if not os.path.exists(pretrained_model):
            print("Running pretraining...")
            cmd = [
                sys.executable, 'pretraining/pretrain.py',
                '--data_dir', DATA_DIR,
                '--output_dir', PRETRAIN_DIR,
                '--languages'] + args.languages + [
                '--domains', 'restaurant',
                '--model_name', model_name
            ]
            subprocess.run(cmd)
        else:
            print(f" Pretrained model already exists: {pretrained_model}")
    
    # Run experiments
    all_results = []
    
    for lang in args.languages:
        for domain in args.domains:
            if '1' in args.experiments or 'all' in args.experiments:
                result = run_experiment_1(lang, domain, model_name)
                all_results.append(result)
            
            if '2' in args.experiments or 'all' in args.experiments:
                result = run_experiment_2(lang, domain, model_name)
                all_results.append(result)
            
            if '3' in args.experiments or 'all' in args.experiments:
                result = run_experiment_3(lang, domain, model_name)
                all_results.append(result)
    
    # Collect and compare results
    print("\n" + "="*60)
    print("Collecting Results")
    print("="*60)
    df = collect_results()
    
    if not df.empty:
        print("\nExperiment Results Summary:")
        print(df[['experiment', 'model', 'language', 'domain', 'eval_rmse_va', 'eval_pcc_v', 'eval_pcc_a']].to_string(index=False))
        
        # Select best models
        print("\n" + "="*60)
        print("Selecting Best Models for Submission")
        print("="*60)
        best_models = select_best_model(df)
    else:
        print("Warning:  No results collected. Make sure experiments completed successfully.")
    
    print("\n" + "="*60)
    print(" All Experiments Completed!")
    print("="*60)
    print(f"Results table: {RESULTS_TABLE}")
    print(f"Best models: {os.path.join(EXPERIMENTS_DIR, 'submission', 'best_models.json')}")
    print(f"\nExperiment directories:")
    print(f"  - Exp 1: {os.path.join(EXPERIMENTS_DIR, 'exp1_direct_finetune')}")
    print(f"  - Exp 2: {os.path.join(EXPERIMENTS_DIR, 'exp2_va_pretrained')}")
    print(f"  - Exp 3: {os.path.join(EXPERIMENTS_DIR, 'exp3_va_finetuned')}")

if __name__ == "__main__":
    main()
