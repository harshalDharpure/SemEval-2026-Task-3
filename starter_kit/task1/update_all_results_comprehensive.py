#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive script to update COMPREHENSIVE_RESULTS_DOMAIN_WISE.md with all experiment results
Handles all languages (eng, rus, ukr, jpn, tat, zho) and all domains
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime

def get_rmse_from_evaluation(lang, domain, pred_dir):
    """Calculate RMSE using evaluation script"""
    try:
        test_dir = Path(f"data/test_20/{lang}")
        if not test_dir.exists():
            return None, None, None
        
        # Convert predictions if needed
        converted_dir = pred_dir / "_converted"
        if not converted_dir.exists():
            subprocess.run([
                sys.executable, 'evaluation/convert_predictions_to_eval_format.py',
                str(pred_dir)
            ], capture_output=True, timeout=60)
        
        # Run evaluation
        result = subprocess.run([
            sys.executable, 'evaluation/eval_task1.py',
            '--test_dir', str(test_dir),
            '--pred_dir', str(converted_dir) if converted_dir.exists() else str(pred_dir)
        ], capture_output=True, text=True, timeout=60)
        
        # Parse output
        rmse_avg = None
        rmse_v = None
        rmse_a = None
        
        for line in result.stdout.split('\n'):
            if domain.lower() in line.lower():
                if 'rmse_avg=' in line:
                    try:
                        rmse_avg = float(line.split('rmse_avg=')[1].split()[0])
                    except:
                        pass
                if 'rmse_v=' in line or 'valence' in line.lower():
                    try:
                        if 'rmse_v=' in line:
                            rmse_v = float(line.split('rmse_v=')[1].split()[0])
                    except:
                        pass
                if 'rmse_a=' in line or 'arousal' in line.lower():
                    try:
                        if 'rmse_a=' in line:
                            rmse_a = float(line.split('rmse_a=')[1].split()[0])
                    except:
                        pass
        
        return rmse_avg, rmse_v, rmse_a
    except Exception as e:
        return None, None, None

def load_all_rmse_data():
    """Load RMSE data from all experiments"""
    results = {}
    languages = ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']
    models = ['base', 'large']
    
    # Experiment 1: Direct Fine-tuning
    print("Loading Experiment 1 results...")
    for model in models:
        for lang in languages:
            exp_dir = Path(f"experiments/exp1_direct_finetune_{model}_language_specific_{lang}")
            if exp_dir.exists():
                results_dir = exp_dir / "results"
                if results_dir.exists():
                    json_files = list(results_dir.glob("finetune_*_results_*.json"))
                    for json_file in json_files:
                        try:
                            with open(json_file) as f:
                                data = json.load(f)
                                domain = data.get('config', {}).get('domain', 'unknown')
                                if domain != 'unknown':
                                    rmse = data.get('best_rmse') or data.get('final_best_rmse')
                                    if isinstance(rmse, str):
                                        continue
                                    if rmse:
                                        key = f"exp1_{model}_{lang}_{domain}"
                                        rmse_v = data.get('best_valence_rmse')
                                        rmse_a = data.get('best_arousal_rmse')
                                        results[key] = {
                                            'rmse': float(rmse),
                                            'rmse_v': float(rmse_v) if rmse_v else None,
                                            'rmse_a': float(rmse_a) if rmse_a else None,
                                            'epoch': data.get('best_epoch', 'N/A'),
                                            'status': '✅ COMPLETE'
                                        }
                        except Exception as e:
                            pass
    
    # Experiment 2: Pretrained Only (Inference) - need to calculate from predictions
    print("Loading Experiment 2 results...")
    for model in models:
        for lang in languages:
            exp_dir = Path(f"experiments/exp2_pretrained_only_{model}_language_specific_{lang}")
            if exp_dir.exists():
                pred_dir = exp_dir / "subtask_1"
                if pred_dir.exists():
                    pred_files = list(pred_dir.glob("pred_*.jsonl"))
                    for pred_file in pred_files:
                        # Extract domain from filename
                        filename = pred_file.stem
                        # Pattern: pred_{lang}_{domain} or pred_{domain}
                        parts = filename.replace('pred_', '').split('_')
                        if len(parts) >= 2:
                            domain = parts[-1]  # Last part is usually domain
                        elif len(parts) == 1:
                            domain = parts[0]
                        else:
                            continue
                        
                        key = f"exp2_{model}_{lang}_{domain}"
                        rmse_avg, rmse_v, rmse_a = get_rmse_from_evaluation(lang, domain, pred_dir)
                        if rmse_avg:
                            results[key] = {
                                'rmse': rmse_avg,
                                'rmse_v': rmse_v,
                                'rmse_a': rmse_a,
                                'epoch': 0,
                                'status': '✅ COMPLETE'
                            }
    
    # Experiment 3: Pretraining + Fine-tuning
    print("Loading Experiment 3 results...")
    for model in models:
        for lang in languages:
            exp_dir = Path(f"experiments/exp3_pretrain_finetune_{model}_language_specific_{lang}_finetune")
            if exp_dir.exists():
                results_dir = exp_dir / "results"
                if results_dir.exists():
                    json_files = list(results_dir.glob("finetune_*_results_*.json"))
                    for json_file in json_files:
                        try:
                            with open(json_file) as f:
                                data = json.load(f)
                                domain = data.get('config', {}).get('domain', 'unknown')
                                if domain != 'unknown':
                                    rmse = data.get('best_rmse') or data.get('final_best_rmse')
                                    if isinstance(rmse, str):
                                        continue
                                    if rmse:
                                        key = f"exp3_{model}_{lang}_{domain}"
                                        rmse_v = data.get('best_valence_rmse')
                                        rmse_a = data.get('best_arousal_rmse')
                                        results[key] = {
                                            'rmse': float(rmse),
                                            'rmse_v': float(rmse_v) if rmse_v else None,
                                            'rmse_a': float(rmse_a) if rmse_a else None,
                                            'epoch': data.get('best_epoch', 'N/A'),
                                            'status': '✅ COMPLETE'
                                        }
                        except Exception as e:
                            pass
    
    return results

def update_markdown_file(results):
    """Update the comprehensive results markdown file"""
    md_file = Path("COMPREHENSIVE_RESULTS_DOMAIN_WISE.md")
    
    if not md_file.exists():
        print(f"Error: {md_file} not found!")
        return
    
    content = md_file.read_text()
    
    # Update last updated date
    content = re.sub(
        r'\*\*Last Updated\*\*:.*',
        f'**Last Updated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        content
    )
    
    # Update status
    total_complete = len([k for k in results.keys() if results[k].get('status') == '✅ COMPLETE'])
    content = re.sub(
        r'\*\*Status\*\*:.*',
        f'**Status**: ✅ COMPLETE ({total_complete} results)',
        content
    )
    
    # Update table rows - find all table rows and update them
    def update_table_row(match):
        line = match.group(0)
        parts = [p.strip() for p in line.split('|')]
        if len(parts) < 7:
            return line
        
        model = parts[1].strip().lower()
        lang = parts[2].strip().lower()
        
        # Get context from surrounding lines
        start_idx = match.start()
        end_idx = match.end()
        before_text = content[:start_idx]
        after_text = content[end_idx:]
        
        # Find experiment number
        exp_num = None
        for ctx_line in before_text.split('\n')[-20:]:
            if '#### Experiment 1' in ctx_line or '### Experiment 1' in ctx_line:
                exp_num = 1
                break
            elif '#### Experiment 2' in ctx_line or '### Experiment 2' in ctx_line:
                exp_num = 2
                break
            elif '#### Experiment 3' in ctx_line or '### Experiment 3' in ctx_line:
                exp_num = 3
                break
        
        # Find domain
        domain = None
        for ctx_line in before_text.split('\n')[-20:]:
            if '### Restaurant' in ctx_line or 'Restaurant Domain' in ctx_line:
                domain = 'restaurant'
                break
            elif '### Laptop' in ctx_line or 'Laptop Domain' in ctx_line:
                domain = 'laptop'
                break
            elif '### Hotel' in ctx_line or 'Hotel Domain' in ctx_line:
                domain = 'hotel'
                break
        
        # If domain is in the table row itself
        if len(parts) >= 4 and parts[3].strip().lower() in ['restaurant', 'laptop', 'hotel']:
            domain = parts[3].strip().lower()
        
        if exp_num and domain and model in ['base', 'large'] and lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
            key = f"exp{exp_num}_{model}_{lang}_{domain}"
            if key in results:
                data = results[key]
                new_parts = parts.copy()
                # Format: | Model | Language | Domain | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
                if len(new_parts) >= 8:
                    new_parts[4] = f" {data['rmse']:.4f} "
                    new_parts[5] = f" {data['rmse_v']:.4f} " if data['rmse_v'] else " - "
                    new_parts[6] = f" {data['rmse_a']:.4f} " if data['rmse_a'] else " - "
                    new_parts[7] = f" {data['epoch']} "
                    new_parts[8] = f" {data['status']} "
                elif len(new_parts) >= 7:
                    # Format: | Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
                    new_parts[3] = f" {data['rmse']:.4f} "
                    new_parts[4] = f" {data['rmse_v']:.4f} " if data['rmse_v'] else " - "
                    new_parts[5] = f" {data['rmse_a']:.4f} " if data['rmse_a'] else " - "
                    new_parts[6] = f" {data['epoch']} "
                    new_parts[7] = f" {data['status']} "
                return '|'.join(new_parts)
        
        return line
    
    # Match table rows (not header rows)
    content = re.sub(
        r'^\|.*\|.*\|.*\|.*\|.*\|.*\|.*\|',
        update_table_row,
        content,
        flags=re.MULTILINE
    )
    
    # Write updated content
    md_file.write_text(content)
    print(f"\n✅ Updated {md_file}")
    print(f"📊 Total results found: {len(results)}")
    print(f"\nSample results:")
    for key in sorted(list(results.keys())[:10]):
        data = results[key]
        rmse_v_str = f"{data['rmse_v']:.4f}" if data['rmse_v'] is not None else "N/A"
        rmse_a_str = f"{data['rmse_a']:.4f}" if data['rmse_a'] is not None else "N/A"
        print(f"  {key}: RMSE={data['rmse']:.4f}, V={rmse_v_str}, A={rmse_a_str}, Epoch={data['epoch']}")

if __name__ == "__main__":
    print("=" * 90)
    print("UPDATING COMPREHENSIVE RESULTS TABLE")
    print("=" * 90)
    results = load_all_rmse_data()
    update_markdown_file(results)
    print("\n" + "=" * 90)
    print("✅ Update complete!")
    print("=" * 90)
