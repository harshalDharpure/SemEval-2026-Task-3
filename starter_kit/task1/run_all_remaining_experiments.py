#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run all remaining experiments for all languages and domains
"""

import os
import sys
import subprocess
from datetime import datetime
from pathlib import Path

def get_free_gpus():
    """Get list of free GPUs"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True
        )
        free_gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 4:
                idx, mem_used, mem_total, util = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                free_mem = mem_total - mem_used
                if util < 10 and free_mem > 30000:  # Less than 10% utilization and >30GB free
                    free_gpus.append(idx)
        return free_gpus if free_gpus else [0, 1, 2, 3, 4]  # Fallback
    except:
        return [0, 1, 2, 3, 4]  # Fallback

def get_available_domains(lang):
    """Get available domains for a language"""
    lang_dir = Path(f"data/train_80/{lang}")
    if not lang_dir.exists():
        return []
    
    domains = set()
    for f in lang_dir.glob("*.jsonl"):
        if 'train' in f.name:
            parts = f.name.replace('_train_80.jsonl', '').replace('_train_alltasks_train_80.jsonl', '').replace('_train_task1_train_80.jsonl', '').split('_')
            if len(parts) >= 2:
                domain = parts[1]
                if domain not in ['alltasks', 'task1']:
                    domains.add(domain)
    return sorted(domains)

def run_in_background(cmd, log_file, gpu=None):
    """Run command in background"""
    env = os.environ.copy()
    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    env['PATH'] = f"{os.environ.get('HOME', '')}/.local/bin:{os.environ.get('PATH', '')}"
    env['PYTHONPATH'] = f"{os.environ.get('HOME', '')}/.local/lib/python3.12/site-packages:{os.environ.get('PYTHONPATH', '')}"
    env['HF_HUB_DISABLE_EXPERIMENTAL_WARNING'] = '1'
    
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(log_file, 'w') as f:
        f.write(f"Started at: {datetime.now()}\n")
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write(f"GPU: {gpu}\n")
        f.write("="*80 + "\n")
    
    process = subprocess.Popen(
        cmd,
        stdout=open(log_file, 'a'),
        stderr=subprocess.STDOUT,
        env=env,
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    return process

def main():
    print("="*80)
    print("RUNNING ALL REMAINING EXPERIMENTS")
    print("="*80)
    
    free_gpus = get_free_gpus()
    print(f"Available GPUs: {free_gpus}\n")
    
    if not free_gpus:
        print("ERROR: No free GPUs available!")
        return
    
    processes = []
    gpu_idx = 0
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # All languages and their domains
    languages = ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']
    
    # Experiment 2: Pretrained Only (for all languages)
    print("1. Running Experiment 2 for all languages...")
    for model in ['base', 'large']:
        for lang in languages:
            gpu = free_gpus[gpu_idx % len(free_gpus)]
            gpu_idx += 1
            log_file = f"experiments/logs/exp2_{model}_{lang}_{timestamp}.log"
            cmd = [
                sys.executable, 'run_experiments.py',
                '--experiment', '2',
                '--model_size', model,
                '--data_structure', 'language_specific',
                '--languages', lang,
                '--gpu', str(gpu)
            ]
            print(f"  Starting Exp2 {model}/{lang} on GPU {gpu}")
            processes.append((run_in_background(cmd, log_file, gpu), f"Exp2-{model}-{lang}"))
    
    # Experiment 1: Direct Fine-tuning (for remaining languages: jpn, tat, zho)
    print("\n2. Running Experiment 1 for remaining languages...")
    for model in ['base', 'large']:
        for lang in ['jpn', 'tat', 'zho']:
            gpu = free_gpus[gpu_idx % len(free_gpus)]
            gpu_idx += 1
            log_file = f"experiments/logs/exp1_{model}_{lang}_{timestamp}.log"
            cmd = [
                sys.executable, 'run_experiments.py',
                '--experiment', '1',
                '--model_size', model,
                '--data_structure', 'language_specific',
                '--languages', lang,
                '--gpu', str(gpu)
            ]
            print(f"  Starting Exp1 {model}/{lang} on GPU {gpu}")
            processes.append((run_in_background(cmd, log_file, gpu), f"Exp1-{model}-{lang}"))
    
    # Experiment 3: Fine-tuning (for remaining languages: jpn, tat, zho)
    print("\n3. Running Experiment 3 fine-tuning for remaining languages...")
    for model in ['base', 'large']:
        for lang in ['jpn', 'tat', 'zho']:
            gpu = free_gpus[gpu_idx % len(free_gpus)]
            gpu_idx += 1
            log_file = f"experiments/logs/exp3_finetune_{model}_{lang}_{timestamp}.log"
            cmd = [
                sys.executable, 'run_experiments.py',
                '--experiment', '3',
                '--model_size', model,
                '--data_structure', 'language_specific',
                '--languages', lang,
                '--skip_pretrain',  # Pretraining already done
                '--gpu', str(gpu)
            ]
            print(f"  Starting Exp3 {model}/{lang} on GPU {gpu}")
            processes.append((run_in_background(cmd, log_file, gpu), f"Exp3-{model}-{lang}"))
    
    print(f"\n{'='*80}")
    print(f"Started {len(processes)} background processes")
    print(f"Monitor with: ps aux | grep run_experiments")
    print(f"Check logs in: experiments/logs/")
    print(f"{'='*80}\n")
    
    # Save process info
    with open(f"experiments/logs/running_processes_{timestamp}.txt", 'w') as f:
        f.write(f"Started at: {datetime.now()}\n")
        f.write(f"Total processes: {len(processes)}\n\n")
        for i, (proc, name) in enumerate(processes):
            f.write(f"{i+1}. {name}: PID {proc.pid}\n")

if __name__ == "__main__":
    main()
