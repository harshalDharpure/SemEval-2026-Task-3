#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Systematic Experiment Starter
Checks completion status and starts all remaining experiments
"""

import os
import sys
import subprocess
import json
import time
from pathlib import Path
from datetime import datetime

# All experiments to run
EXPERIMENTS = [
    # Experiment 1: Direct Fine-tuning
    # 1.1 Language-Specific
    {'exp': '1', 'model': 'base', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'large', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'xl', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'mbert', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '1', 'model': 'mdeberta', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    # 1.2 Multilingual Shuffled
    {'exp': '1', 'model': 'base', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'large', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'xl', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'mbert', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '1', 'model': 'mdeberta', 'data': 'multilingual_shuffled', 'langs': None},
    
    # Experiment 3: Pretraining + Fine-tuning
    # 3.1 Language-Specific
    {'exp': '3', 'model': 'base', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'large', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'xl', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'mbert', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    {'exp': '3', 'model': 'mdeberta', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    # 3.2 Multilingual Shuffled
    {'exp': '3', 'model': 'base', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'large', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'xl', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'mbert', 'data': 'multilingual_shuffled', 'langs': None},
    {'exp': '3', 'model': 'mdeberta', 'data': 'multilingual_shuffled', 'langs': None},
]

def check_experiment_completed(exp_config):
    """Check if experiment has been completed by looking for prediction files"""
    exp_num = exp_config['exp']
    model = exp_config['model']
    data_structure = exp_config['data']
    langs = exp_config['langs']
    
    if exp_num == '1':
        exp_dir_pattern = f"exp1_direct_finetune_{model}_{data_structure}"
    elif exp_num == '3':
        exp_dir_pattern = f"exp3_va_finetuned_{model}_{data_structure}"
    else:
        return False
    
    exp_dir = Path(f"experiments/{exp_dir_pattern}")
    
    if data_structure == 'language_specific' and langs:
        # Check if all languages have prediction files
        all_complete = True
        for lang in langs:
            lang_dirs = list(exp_dir.glob(f"*{lang}*"))
            if not lang_dirs:
                all_complete = False
                break
            # Check for prediction files
            pred_files = list(lang_dirs[0].glob("**/pred_*.jsonl"))
            if not pred_files:
                all_complete = False
                break
        return all_complete
    elif data_structure == 'multilingual_shuffled':
        # Check for prediction files in multilingual directory
        pred_files = list(exp_dir.glob("**/pred_*.jsonl"))
        return len(pred_files) > 0
    
    return False

def get_free_gpu():
    """Get a free GPU (>=8GB free, <50% util)"""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', 
             '--format=csv,noheader,nounits'],
            text=True
        )
        for line in output.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 3:
                gpu_id, free_mb, util = map(int, parts)
                free_gb = free_mb / 1024
                if free_gb >= 8 and util < 50:
                    return gpu_id
    except Exception:
        pass
    return None

def start_experiment(exp_config, gpu_id):
    """Start an experiment on the specified GPU"""
    cmd = [
        sys.executable, 'run_experiments.py',
        '--experiment', exp_config['exp'],
        '--model_size', exp_config['model'],
        '--data_structure', exp_config['data'],
        '--gpu', str(gpu_id)
    ]
    
    if exp_config['langs']:
        cmd.extend(['--languages'] + exp_config['langs'])
    
    if exp_config['exp'] == '3':
        cmd.append('--skip_pretrain')  # Skip pretraining if already done
    
    log_file = f"experiments/auto_run_exp{exp_config['exp']}_{exp_config['model']}_{exp_config['data']}_{gpu_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    print(f"\n{'='*80}")
    print(f"Starting: Exp{exp_config['exp']} | {exp_config['model']} | {exp_config['data']}")
    print(f"GPU: {gpu_id} | Command: {' '.join(cmd)}")
    print(f"Log: {log_file}")
    print(f"{'='*80}\n")
    
    with open(log_file, 'w') as f:
        f.write(f"Started: {datetime.now().isoformat()}\n")
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write(f"{'='*80}\n\n")
    
    process = subprocess.Popen(
        cmd,
        stdout=open(log_file, 'a'),
        stderr=subprocess.STDOUT,
        env=env,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    
    return process.pid, log_file

def main():
    print(f"{'='*80}")
    print("Systematic Experiment Starter")
    print(f"{'='*80}\n")
    
    # Check completion status
    pending = []
    completed = []
    
    for exp_config in EXPERIMENTS:
        if check_experiment_completed(exp_config):
            completed.append(exp_config)
            print(f"✅ COMPLETED: Exp{exp_config['exp']} | {exp_config['model']} | {exp_config['data']}")
        else:
            pending.append(exp_config)
            print(f"⏳ PENDING:   Exp{exp_config['exp']} | {exp_config['model']} | {exp_config['data']}")
    
    print(f"\n{'='*80}")
    print(f"Summary: {len(completed)} completed, {len(pending)} pending")
    print(f"{'='*80}\n")
    
    if not pending:
        print("All experiments completed!")
        return
    
    # Start pending experiments
    print("Starting pending experiments...\n")
    started = []
    
    for exp_config in pending:
        gpu_id = get_free_gpu()
        if gpu_id is None:
            print(f"⚠️  No free GPU available for: Exp{exp_config['exp']} | {exp_config['model']} | {exp_config['data']}")
            print("   Waiting for GPU to become available...")
            time.sleep(30)
            gpu_id = get_free_gpu()
            if gpu_id is None:
                print("   Skipping for now, will retry later")
                continue
        
        pid, log_file = start_experiment(exp_config, gpu_id)
        started.append((exp_config, pid, log_file))
        print(f"✅ Started PID {pid}")
        time.sleep(10)  # Brief pause between starts
    
    print(f"\n{'='*80}")
    print(f"Started {len(started)} experiments")
    print(f"{'='*80}\n")
    
    # Save status
    status_file = 'experiments/experiment_status.json'
    status = {
        'last_update': datetime.now().isoformat(),
        'completed': len(completed),
        'pending': len(pending),
        'started': len(started),
        'started_experiments': [
            {
                'exp': e['exp'],
                'model': e['model'],
                'data': e['data'],
                'pid': p,
                'log': l
            }
            for e, p, l in started
        ]
    }
    
    with open(status_file, 'w') as f:
        json.dump(status, f, indent=2)
    
    print(f"Status saved to {status_file}")

if __name__ == "__main__":
    main()
