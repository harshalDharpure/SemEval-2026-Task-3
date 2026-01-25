#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Continue All Remaining Experiments
Checks status and starts next batch of experiments
"""

import os
import sys
import subprocess
import json
import time
from pathlib import Path
from datetime import datetime

# Priority order of experiments
PRIORITY_EXPERIMENTS = [
    # Exp1: Direct Fine-tuning - Language-Specific
    {'exp': '1', 'model': 'large', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'xl', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'mbert', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'mdeberta', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    
    # Exp1: Direct Fine-tuning - Multilingual Shuffled
    {'exp': '1', 'model': 'base', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'large', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'xl', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'mbert', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'mdeberta', 'data': 'multilingual_shuffled', 'langs': None},
    
    # Exp3: Pretrain + Fine-tune - Language-Specific
    {'exp': '3', 'model': 'base', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'large', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'xl', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'mbert', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'mdeberta', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    
    # Exp3: Pretrain + Fine-tune - Multilingual Shuffled
    {'exp': '3', 'model': 'base', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'large', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'xl', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'mbert', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'mdeberta', 'data': 'multilingual_shuffled', 'langs': None},
]

def check_completed(exp_config):
    """Check if experiment is completed"""
    exp_num = exp_config['exp']
    model = exp_config['model']
    data = exp_config['data']
    langs = exp_config['langs']
    
    if exp_num == '1':
        if data == 'language_specific' and langs:
            for lang in langs:
                exp_dir = Path(f"experiments/exp1_direct_finetune_{model}_{data}_{lang}")
                if not exp_dir.exists():
                    return False
                preds = list(exp_dir.glob("**/pred_*.jsonl"))
                if not preds:
                    return False
            return True
        elif data == 'multilingual_shuffled':
            exp_dir = Path(f"experiments/exp1_direct_finetune_{model}_{data}")
            if not exp_dir.exists():
                return False
            preds = list(exp_dir.glob("**/pred_*.jsonl"))
            return len(preds) > 0
    elif exp_num == '3':
        if data == 'language_specific' and langs:
            for lang in langs:
                exp_dir = Path(f"experiments/exp3_va_finetuned_{model}_{data}_{lang}")
                if not exp_dir.exists():
                    return False
                preds = list(exp_dir.glob("**/pred_*.jsonl"))
                if not preds:
                    return False
            return True
        elif data == 'multilingual_shuffled':
            exp_dir = Path(f"experiments/exp3_va_finetuned_{model}_{data}")
            if not exp_dir.exists():
                return False
            preds = list(exp_dir.glob("**/pred_*.jsonl"))
            return len(preds) > 0
    
    return False

def get_free_gpus():
    """Get list of free GPUs"""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', 
             '--format=csv,noheader,nounits'],
            text=True
        )
        free_gpus = []
        for line in output.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 3:
                gpu_id, free_mb, util = map(int, parts)
                free_gb = free_mb / 1024
                # Require >=8GB free and <60% utilization
                if free_gb >= 8 and util < 60:
                    free_gpus.append(gpu_id)
        return free_gpus
    except Exception:
        return []

def start_exp(exp_config, gpu_id):
    """Start experiment"""
    cmd = [sys.executable, 'run_experiments.py',
           '--experiment', exp_config['exp'],
           '--model_size', exp_config['model'],
           '--data_structure', exp_config['data'],
           '--gpu', str(gpu_id)]
    
    if exp_config['langs']:
        cmd.extend(['--languages'] + exp_config['langs'])
    
    if exp_config['exp'] == '3':
        cmd.append('--skip_pretrain')
    
    log_file = f"experiments/auto_exp{exp_config['exp']}_{exp_config['model']}_{exp_config['data']}_{gpu_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    print(f"Starting: Exp{exp_config['exp']} | {exp_config['model']} | {exp_config['data']} on GPU {gpu_id}")
    
    with open(log_file, 'w') as f:
        f.write(f"Started: {datetime.now().isoformat()}\n")
        f.write(f"Command: {' '.join(cmd)}\n\n")
    
    subprocess.Popen(
        cmd,
        stdout=open(log_file, 'a'),
        stderr=subprocess.STDOUT,
        env=env
    )
    
    return log_file

def main():
    print(f"{'='*80}")
    print("Continue All Remaining Experiments")
    print(f"{'='*80}\n")
    
    # Check status
    completed = []
    pending = []
    
    for exp_config in PRIORITY_EXPERIMENTS:
        if check_completed(exp_config):
            completed.append(exp_config)
        else:
            pending.append(exp_config)
    
    print(f"Completed: {len(completed)}")
    print(f"Pending: {len(pending)}\n")
    
    if not pending:
        print("All experiments completed!")
        return
    
    # Start as many as possible
    free_gpus = get_free_gpus()
    print(f"Free GPUs: {free_gpus}\n")
    
    started = 0
    for exp_config in pending[:len(free_gpus)]:
        if not free_gpus:
            break
        gpu_id = free_gpus.pop(0)
        start_exp(exp_config, gpu_id)
        started += 1
        time.sleep(5)
    
    print(f"\nStarted {started} experiments")
    
    # Save status
    status = {
        'timestamp': datetime.now().isoformat(),
        'completed': len(completed),
        'pending': len(pending),
        'started': started
    }
    
    with open('experiments/experiment_status.json', 'w') as f:
        json.dump(status, f, indent=2)

if __name__ == "__main__":
    main()
