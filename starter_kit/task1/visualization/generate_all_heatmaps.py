#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate heatmaps for all experiments

This script automatically generates heatmap visualizations for all completed experiments.
"""

import subprocess
import sys
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import matplotlib
        import seaborn
        return True
    except ImportError:
        print("❌ Required dependencies not found!")
        print("   Please install: pip install matplotlib seaborn")
        return False

def find_prediction_dirs():
    """Find all prediction directories from experiments"""
    pred_dirs = []
    
    # Experiment 1
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
            exp_dir = Path(f"experiments/exp1_direct_finetune_{model}_language_specific_{lang}")
            pred_dir = exp_dir / "subtask_1"
            if pred_dir.exists():
                pred_dirs.append(('Exp1', model, lang, pred_dir))
    
    # Experiment 2
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
            exp_dir = Path(f"experiments/exp2_pretrained_only_{model}_language_specific_{lang}")
            pred_dir = exp_dir / "subtask_1"
            if pred_dir.exists():
                pred_dirs.append(('Exp2', model, lang, pred_dir))
    
    # Experiment 3
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
            exp_dir = Path(f"experiments/exp3_pretrain_finetune_{model}_language_specific_{lang}_finetune")
            pred_dir = exp_dir / "subtask_1"
            if pred_dir.exists():
                pred_dirs.append(('Exp3', model, lang, pred_dir))
    
    return pred_dirs

def main():
    print("="*90)
    print("GENERATING HEATMAPS FOR ALL EXPERIMENTS")
    print("="*90)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Find all prediction directories
    pred_dirs = find_prediction_dirs()
    print(f"\n📊 Found {len(pred_dirs)} experiment directories with predictions")
    
    # Create output directory
    output_dir = Path("visualization/heatmaps")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate heatmaps
    script_path = Path("visualization/heatmap_aspect_errors.py")
    if not script_path.exists():
        print(f"❌ Heatmap script not found: {script_path}")
        return
    
    success_count = 0
    for exp_name, model, lang, pred_dir in pred_dirs:
        print(f"\n{'='*90}")
        print(f"Processing: {exp_name} - {model} - {lang}")
        print(f"{'='*90}")
        
        # Get available domains for this language
        test_dir = Path(f"data/test_20/{lang}")
        if not test_dir.exists():
            continue
        
        domains = set()
        for f in test_dir.glob("*.jsonl"):
            if 'test' in f.name:
                parts = f.name.replace('_test_20.jsonl', '').split('_')
                if len(parts) >= 2:
                    domain = parts[1]
                    if domain not in ['alltasks', 'task1']:
                        domains.add(domain)
        
        for domain in domains:
            print(f"\n  📈 Generating heatmap for {lang}/{domain}...")
            
            cmd = [
                sys.executable,
                str(script_path),
                '--test_dir', 'data/test_20',
                '--pred_dir', str(pred_dir),
                '--output_dir', str(output_dir),
                '--lang', lang,
                '--domain', domain,
                '--metric', 'rmse',
                '--dimension', 'both',
                '--min_samples', '3'
            ]
            
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if result.returncode == 0:
                    success_count += 1
                    print(f"    ✅ Success")
                else:
                    print(f"    ⚠️  Error: {result.stderr[:200]}")
            except Exception as e:
                print(f"    ❌ Exception: {e}")
    
    print(f"\n{'='*90}")
    print(f"✅ COMPLETE!")
    print(f"   Generated {success_count} heatmaps")
    print(f"   Output directory: {output_dir}")
    print(f"{'='*90}")

if __name__ == "__main__":
    main()
