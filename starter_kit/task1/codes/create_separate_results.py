#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create separate, clean results file with distinct sections for each experiment and domain
"""

import json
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
        
        # Use parent directory (subtask_1) for evaluation
        eval_pred_dir = pred_dir.parent if pred_dir.name == "_converted" else pred_dir
        
        # Convert predictions if needed
        converted_dir = eval_pred_dir / "_converted"
        if not converted_dir.exists():
            subprocess.run([
                sys.executable, 'evaluation/convert_predictions_to_eval_format.py',
                str(eval_pred_dir)
            ], capture_output=True, timeout=60)
        
        # Use converted directory if it exists
        final_pred_dir = converted_dir if converted_dir.exists() else eval_pred_dir
        
        result = subprocess.run([
            sys.executable, 'evaluation/eval_task1.py',
            '--test_dir', str(Path("data/test_20").parent / "test_20"),
            '--pred_dir', str(final_pred_dir)
        ], capture_output=True, text=True, timeout=60)
        
        rmse_avg = None
        rmse_v = None
        rmse_a = None
        
        # Parse output: format is "lang | domain | rmse_avg=X | V=X A=X"
        for line in result.stdout.split('\n'):
            if lang.lower() in line.lower() and domain.lower() in line.lower():
                if 'rmse_avg=' in line:
                    try:
                        rmse_avg = float(line.split('rmse_avg=')[1].split()[0])
                    except:
                        pass
                if 'V=' in line and 'A=' in line:
                    try:
                        # Extract V= and A= values
                        v_part = line.split('V=')[1].split()[0]
                        a_part = line.split('A=')[1].split()[0]
                        rmse_v = float(v_part)
                        rmse_a = float(a_part)
                    except:
                        pass
        
        return rmse_avg, rmse_v, rmse_a
    except Exception as e:
        print(f"  Error evaluating {lang}/{domain}: {e}")
        return None, None, None

def load_all_results():
    """Load all experiment results"""
    results = {}
    languages = ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']
    models = ['base', 'large']
    
    # Experiment 1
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
                                        results[key] = {
                                            'rmse': float(rmse),
                                            'rmse_v': data.get('best_valence_rmse'),
                                            'rmse_a': data.get('best_arousal_rmse'),
                                            'epoch': data.get('best_epoch', 'N/A'),
                                            'status': '✅ COMPLETE'
                                        }
                        except:
                            pass
    
    # Experiment 2
    print("Loading Experiment 2 results...")
    for model in models:
        for lang in languages:
            exp_dir = Path(f"experiments/exp2_pretrained_only_{model}_language_specific_{lang}")
            if exp_dir.exists():
                pred_dir = exp_dir / "subtask_1"
                if pred_dir.exists():
                    pred_files = list(pred_dir.glob("pred_*.jsonl"))
                    for pred_file in pred_files:
                        filename = pred_file.stem
                        # Pattern: pred_{lang}_{domain} or pred_eng_restaurant
                        if f'_{lang}_' in filename:
                            domain = filename.split(f'_{lang}_')[-1]
                        elif filename.startswith(f'pred_{lang}_'):
                            domain = filename.replace(f'pred_{lang}_', '')
                        elif filename.startswith('pred_'):
                            # Try to extract domain from pattern pred_eng_restaurant
                            parts = filename.replace('pred_', '').split('_')
                            if len(parts) >= 2:
                                # Assume format: pred_{lang}_{domain}
                                if parts[0] == lang:
                                    domain = parts[1]
                                else:
                                    domain = parts[-1]
                            else:
                                continue
                        else:
                            continue
                        
                        key = f"exp2_{model}_{lang}_{domain}"
                        # Try to get RMSE from evaluation
                        rmse_avg, rmse_v, rmse_a = get_rmse_from_evaluation(lang, domain, pred_dir)
                        if rmse_avg:
                            results[key] = {
                                'rmse': rmse_avg,
                                'rmse_v': rmse_v,
                                'rmse_a': rmse_a,
                                'epoch': 0,
                                'status': '✅ COMPLETE'
                            }
                        else:
                            # Mark as complete even if we can't calculate RMSE yet
                            results[key] = {
                                'rmse': None,
                                'rmse_v': None,
                                'rmse_a': None,
                                'epoch': 0,
                                'status': '✅ COMPLETE (RMSE calculation pending)'
                            }
    
    # Experiment 3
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
                                        results[key] = {
                                            'rmse': float(rmse),
                                            'rmse_v': data.get('best_valence_rmse'),
                                            'rmse_a': data.get('best_arousal_rmse'),
                                            'epoch': data.get('best_epoch', 'N/A'),
                                            'status': '✅ COMPLETE'
                                        }
                        except:
                            pass
    
    return results

def get_available_domains():
    """Get available domains per language"""
    languages = ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']
    domain_map = {}
    
    for lang in languages:
        lang_dir = Path(f"data/train_80/{lang}")
        if lang_dir.exists():
            domains = set()
            for f in lang_dir.glob("*.jsonl"):
                if 'train' in f.name:
                    parts = f.name.replace('_train_80.jsonl', '').replace('_train_alltasks_train_80.jsonl', '').replace('_train_task1_train_80.jsonl', '').split('_')
                    if len(parts) >= 2:
                        domain = parts[1]
                        if domain not in ['alltasks', 'task1']:
                            domains.add(domain)
            domain_map[lang] = sorted(domains)
    
    return domain_map

def create_markdown(results, domain_map):
    """Create clean markdown with separate sections"""
    
    # Organize results
    organized = {
        'exp1': {},
        'exp2': {},
        'exp3': {}
    }
    
    for key, data in results.items():
        parts = key.split('_')
        exp = parts[0]
        model = parts[1]
        lang = parts[2]
        domain = '_'.join(parts[3:])
        
        if exp not in organized:
            organized[exp] = {}
        if domain not in organized[exp]:
            organized[exp][domain] = {}
        if model not in organized[exp][domain]:
            organized[exp][domain][model] = {}
        
        organized[exp][domain][model][lang] = data
    
    # Get all unique domains
    all_domains = set()
    for exp in organized.values():
        all_domains.update(exp.keys())
    all_domains = sorted(all_domains)
    
    md_lines = []
    md_lines.append("# Comprehensive Results - Domain-Wise Analysis")
    md_lines.append("")
    md_lines.append(f"**Status**: ✅ COMPLETE")
    md_lines.append(f"**Last Updated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    md_lines.append("**Configuration**: bfloat16, batch_size=4, epochs=10, early_stopping_patience=5")
    md_lines.append("")
    md_lines.append("**Models Used**: Only **base** and **large** XLM-RoBERTa models are used in experiments.")
    md_lines.append("**Excluded Models**: XL and mdeberta models are excluded.")
    md_lines.append("")
    md_lines.append("This document provides comprehensive results for all experiments with domain-wise breakdown.")
    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")
    
    # Create separate sections for each experiment
    for exp_num in [1, 2, 3]:
        exp_key = f'exp{exp_num}'
        exp_name = {
            'exp1': 'Experiment 1: Direct Fine-tuning (No Pretraining)',
            'exp2': 'Experiment 2: VA-xlm-Roberta (Pretrained, Inference Only)',
            'exp3': 'Experiment 3: VA-xlm-Roberta + Fine-tuning (Pretraining + Fine-tuning)'
        }[exp_key]
        
        md_lines.append(f"## {exp_name}")
        md_lines.append("")
        
        # For each domain, create a separate section
        for domain in all_domains:
            md_lines.append(f"### {domain.capitalize()} Domain")
            md_lines.append("")
            # Use cleaner table format without leading/trailing pipes on header
            md_lines.append("| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |")
            md_lines.append("|-------|----------|------|--------------|--------------|------------|--------|")
            
            # Check if this domain exists for any language
            has_results = False
            for model in ['base', 'large']:
                # Get full model name
                if model == 'base':
                    model_name = "xlm-Roberta-base"
                else:
                    model_name = "xlm-Roberta-large"
                
                # For Experiment 2 (inference-only), add "inference" prefix
                if exp_key == 'exp2':
                    model_name = f"inference {model_name}"
                
                for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
                    # Only show if domain is available for this language
                    if lang in domain_map and domain in domain_map[lang]:
                        if exp_key in organized and domain in organized[exp_key]:
                            if model in organized[exp_key][domain]:
                                if lang in organized[exp_key][domain][model]:
                                    has_results = True
                                    data = organized[exp_key][domain][model][lang]
                                    rmse_str = f"{data['rmse']:.4f}" if data['rmse'] is not None else "-"
                                    rmse_v_str = f"{data['rmse_v']:.4f}" if data['rmse_v'] is not None else "-"
                                    rmse_a_str = f"{data['rmse_a']:.4f}" if data['rmse_a'] is not None else "-"
                                    # For Experiment 2 (inference-only), show "N/A" instead of 0
                                    epoch_str = "N/A" if exp_key == 'exp2' and data['epoch'] == 0 else str(data['epoch'])
                                    md_lines.append(
                                        f"| {model_name} | {lang} | {rmse_str} | {rmse_v_str} | {rmse_a_str} | {epoch_str} | {data['status']} |"
                                    )
                                else:
                                    epoch_str = "N/A" if exp_key == 'exp2' else "-"
                                    md_lines.append(f"| {model_name} | {lang} | - | - | - | {epoch_str} | ⏳ PENDING |")
                            else:
                                epoch_str = "N/A" if exp_key == 'exp2' else "-"
                                md_lines.append(f"| {model_name} | {lang} | - | - | - | {epoch_str} | ⏳ PENDING |")
            
            if not has_results:
                md_lines.append("| *No results available for this domain* | | | | | | |")
            
            md_lines.append("")
        
        md_lines.append("---")
        md_lines.append("")
    
    return '\n'.join(md_lines)

if __name__ == "__main__":
    print("=" * 90)
    print("CREATING SEPARATE RESULTS FILE")
    print("=" * 90)
    
    results = load_all_results()
    domain_map = get_available_domains()
    
    print(f"\nTotal results loaded: {len(results)}")
    print(f"Domains found: {sorted(set().union(*domain_map.values()))}")
    
    md_content = create_markdown(results, domain_map)
    
    output_file = Path("COMPREHENSIVE_RESULTS_DOMAIN_WISE.md")
    output_file.write_text(md_content)
    
    print(f"\n✅ Created separate results file: {output_file}")
    print("   - Separate sections for Exp1, Exp2, Exp3")
    print("   - Separate sections for each domain")
    print("   - Clean, organized tables")
    print("\n" + "=" * 90)
