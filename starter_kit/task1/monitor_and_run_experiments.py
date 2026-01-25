#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU Monitor and Experiment Runner
Monitors GPU availability and automatically starts experiments when GPUs free up
"""

import os
import sys
import subprocess
import time
import json
from datetime import datetime
from pathlib import Path

def get_gpu_status():
    """Get GPU status and return list of free GPUs"""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free,memory.total,utilization.gpu', 
             '--format=csv,noheader,nounits'],
            text=True
        )
        free_gpus = []
        for line in output.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 4:
                gpu_id, free_mb, total_mb, util = map(int, parts)
                free_gb = free_mb / 1024
                total_gb = total_mb / 1024
                free_pct = (free_mb / total_mb) * 100
                
                # Consider GPU free if: >8GB free AND <30% utilization
                if free_gb > 8 and util < 30:
                    free_gpus.append({
                        'id': gpu_id,
                        'free_gb': free_gb,
                        'total_gb': total_gb,
                        'free_pct': free_pct,
                        'util': util
                    })
        return free_gpus
    except Exception as e:
        print(f"Error querying GPUs: {e}")
        return []

def run_experiment_queue():
    """Run experiments from queue when GPUs are available"""
    
    # Experiment queue (priority order)
    experiment_queue = [
        # Experiment 1: Direct fine-tuning, language-specific
        {'exp': '1', 'model': 'base', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
        {'exp': '1', 'model': 'large', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
        
        # Experiment 1: Multilingual shuffled
        {'exp': '1', 'model': 'base', 'data': 'multilingual_shuffled', 'langs': None},
        {'exp': '1', 'model': 'large', 'data': 'multilingual_shuffled', 'langs': None},
        
        # Experiment 3: Pretrain + Finetune (language-specific)
        {'exp': '3', 'model': 'base', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
        {'exp': '3', 'model': 'large', 'data': 'language_specific', 'langs': ['eng', 'jpn', 'rus', 'tat', 'ukr', 'zho']},
    ]
    
    completed_file = 'experiments/completed_experiments.json'
    
    # Load completed experiments
    completed = set()
    if os.path.exists(completed_file):
        with open(completed_file, 'r') as f:
            completed_data = json.load(f)
            completed = set(tuple(x) for x in completed_data.get('completed', []))
    
    print(f"Starting GPU monitor and experiment runner...")
    print(f"Completed experiments: {len(completed)}")
    print(f"Total experiments in queue: {len(experiment_queue)}")
    print(f"{'='*80}\n")
    
    while True:
        free_gpus = get_gpu_status()
        
        if free_gpus:
            print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Found {len(free_gpus)} free GPU(s):")
            for gpu in free_gpus:
                print(f"  GPU {gpu['id']}: {gpu['free_gb']:.1f}GB free ({gpu['free_pct']:.1f}%), Util: {gpu['util']}%")
            
            # Try to start experiments on free GPUs
            for exp_config in experiment_queue:
                exp_key = (exp_config['exp'], exp_config['model'], exp_config['data'], 
                          tuple(exp_config['langs']) if exp_config['langs'] else None)
                
                if exp_key in completed:
                    continue  # Skip already completed
                
                if not free_gpus:
                    break  # No more free GPUs
                
                gpu = free_gpus.pop(0)  # Use first free GPU
                
                # Build command
                cmd = [
                    sys.executable, 'run_experiments.py',
                    '--experiment', exp_config['exp'],
                    '--model_size', exp_config['model'],
                    '--data_structure', exp_config['data'],
                    '--gpu', str(gpu['id'])
                ]
                
                if exp_config['langs']:
                    cmd.extend(['--languages'] + exp_config['langs'])
                
                print(f"\n{'='*80}")
                print(f"Starting experiment on GPU {gpu['id']}:")
                print(f"  Experiment: {exp_config['exp']}, Model: {exp_config['model']}, Data: {exp_config['data']}")
                print(f"  Command: {' '.join(cmd)}")
                print(f"{'='*80}\n")
                
                # Run in background
                log_file = f"experiments/monitor_run_{exp_config['exp']}_{exp_config['model']}_{exp_config['data']}_{gpu['id']}.log"
                with open(log_file, 'a') as f:
                    f.write(f"\n{'='*80}\n")
                    f.write(f"Started: {datetime.now().isoformat()}\n")
                    f.write(f"Command: {' '.join(cmd)}\n")
                    f.write(f"{'='*80}\n")
                
                # Start process
                env = os.environ.copy()
                env['CUDA_VISIBLE_DEVICES'] = str(gpu['id'])
                env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
                
                process = subprocess.Popen(
                    cmd,
                    stdout=open(log_file, 'a'),
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=os.path.dirname(os.path.abspath(__file__))
                )
                
                print(f"Started process PID {process.pid}, logging to {log_file}")
                
                # Mark as started (we'll check completion separately)
                time.sleep(2)  # Brief pause before checking next GPU
        else:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] No free GPUs, waiting...")
        
        time.sleep(60)  # Check every minute

if __name__ == "__main__":
    try:
        run_experiment_queue()
    except KeyboardInterrupt:
        print("\nMonitor stopped by user")
