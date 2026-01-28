#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate CSV heatmap data for all experiments

This script automatically generates CSV files with error data for all completed experiments.
These CSV files can be imported into Excel/Google Sheets to create heatmaps.
"""

import subprocess
import sys
from pathlib import Path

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
    print("GENERATING CSV HEATMAP DATA FOR ALL EXPERIMENTS")
    print("="*90)
    
    # Find all prediction directories
    pred_dirs = find_prediction_dirs()
    print(f"\n📊 Found {len(pred_dirs)} experiment directories with predictions")
    
    # Create output directory
    output_dir = Path("visualization/heatmaps_csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate CSV files
    script_path = Path("visualization/heatmap_aspect_errors_csv.py")
    if not script_path.exists():
        print(f"❌ CSV script not found: {script_path}")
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
            print(f"\n  📈 Generating CSV for {lang}/{domain}...")
            
            cmd = [
                sys.executable,
                str(script_path),
                '--test_dir', 'data/test_20',
                '--pred_dir', str(pred_dir),
                '--output_dir', str(output_dir),
                '--lang', lang,
                '--domain', domain,
                '--metric', 'rmse',
                '--min_samples', '3'
            ]
            
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if result.returncode == 0:
                    if "Exported CSV" in result.stdout or "✅ Exported CSV" in result.stdout:
                        success_count += 1
                        print(f"    ✅ Success")
                    else:
                        print(f"    ⚠️  No data exported")
                else:
                    print(f"    ⚠️  Error: {result.stderr[:200]}")
            except Exception as e:
                print(f"    ❌ Exception: {e}")
    
    print(f"\n{'='*90}")
    print(f"✅ COMPLETE!")
    print(f"   Generated {success_count} CSV files")
    print(f"   Output directory: {output_dir}")
    print(f"\n💡 Next steps:")
    print(f"   1. Import CSV files into Excel/Google Sheets")
    print(f"   2. Create heatmaps using conditional formatting")
    print(f"   3. Or install matplotlib/seaborn to generate PNG heatmaps")
    print(f"{'='*90}")

if __name__ == "__main__":
    main()
