#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Update COMPREHENSIVE_RESULTS_DOMAIN_WISE.md with actual RMSE values
"""

import json
import re
from pathlib import Path
from datetime import datetime

def load_rmse_data():
    """Load RMSE data from result JSON files"""
    results = {}
    
    # Experiment 1
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr']:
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
                                rmse = data.get('best_rmse') or data.get('final_best_rmse')
                                if rmse:
                                    key = f"exp1_{model}_{lang}_{domain}"
                                    if key not in results or json_file.stat().st_mtime > Path(results[key]['file']).stat().st_mtime:
                                        results[key] = {
                                            'rmse': rmse,
                                            'epoch': data.get('best_epoch', 'N/A'),
                                            'status': '✅ COMPLETE'
                                        }
                        except:
                            pass
    
    # Experiment 2
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr']:
            exp_dir = Path(f"experiments/exp2_pretrained_only_{model}_language_specific_{lang}")
            if exp_dir.exists():
                results_dir = exp_dir / "results"
                if results_dir.exists():
                    json_files = list(results_dir.glob("finetune_*_results_*.json"))
                    for json_file in json_files:
                        try:
                            with open(json_file) as f:
                                data = json.load(f)
                                domain = data.get('config', {}).get('domain', 'unknown')
                                rmse = data.get('best_rmse') or data.get('final_best_rmse')
                                if rmse:
                                    key = f"exp2_{model}_{lang}_{domain}"
                                    if key not in results or json_file.stat().st_mtime > Path(results[key]['file']).stat().st_mtime:
                                        results[key] = {
                                            'rmse': rmse,
                                            'epoch': data.get('best_epoch', 0),
                                            'status': '✅ COMPLETE'
                                        }
                        except:
                            pass
    
    # Experiment 3
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr']:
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
                                rmse = data.get('best_rmse') or data.get('final_best_rmse')
                                if rmse:
                                    key = f"exp3_{model}_{lang}_{domain}"
                                    if key not in results or json_file.stat().st_mtime > Path(results[key]['file']).stat().st_mtime:
                                        results[key] = {
                                            'rmse': rmse,
                                            'epoch': data.get('best_epoch', 'N/A'),
                                            'status': '✅ COMPLETE'
                                        }
                        except:
                            pass
    
    return results

def update_markdown_file(results):
    """Update the comprehensive results markdown file"""
    md_file = Path("COMPREHENSIVE_RESULTS_DOMAIN_WISE.md")
    
    if not md_file.exists():
        print(f"Error: {md_file} not found!")
        return
    
    content = md_file.read_text()
    lines = content.split('\n')
    new_lines = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Update last updated date
        if '**Last Updated**:' in line:
            line = f'**Last Updated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
        
        # Update status
        if line.startswith('**Status**:'):
            total_complete = len([k for k in results.keys() if results[k].get('status') == '✅ COMPLETE'])
            status = "✅ COMPLETE" if total_complete > 0 else "In Progress"
            line = f'**Status**: {status}'
        
        # Update table rows - look for pattern: | model | lang | - | - | - | - | ⏳ PENDING |
        if '|' in line and ('base' in line.lower() or 'large' in line.lower()):
            # Try to match table row pattern
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 7:
                model = parts[1].strip().lower()
                lang = parts[2].strip().lower()
                
                # Determine which experiment and domain based on context
                # Check previous lines for context
                context_lines = lines[max(0, i-10):i]
                exp_num = None
                domain = None
                
                for ctx_line in reversed(context_lines):
                    if 'Experiment 1' in ctx_line or '#### Experiment 1' in ctx_line:
                        exp_num = 1
                        break
                    elif 'Experiment 2' in ctx_line or '#### Experiment 2' in ctx_line:
                        exp_num = 2
                        break
                    elif 'Experiment 3' in ctx_line or '#### Experiment 3' in ctx_line:
                        exp_num = 3
                        break
                
                for ctx_line in reversed(context_lines):
                    if 'Restaurant Domain' in ctx_line or '### Restaurant' in ctx_line:
                        domain = 'restaurant'
                        break
                    elif 'Laptop Domain' in ctx_line or '### Laptop' in ctx_line:
                        domain = 'laptop'
                        break
                
                if exp_num and domain and model in ['base', 'large'] and lang in ['eng', 'rus', 'ukr']:
                    key = f"exp{exp_num}_{model}_{lang}_{domain}"
                    if key in results:
                        data = results[key]
                        # Replace the line with updated values
                        # Format: | model | lang | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
                        new_parts = parts.copy()
                        new_parts[3] = f" {data['rmse']:.4f} "
                        new_parts[4] = " - "  # Valence RMSE not available in current data
                        new_parts[5] = " - "  # Arousal RMSE not available in current data
                        new_parts[6] = f" {data['epoch']} "
                        new_parts[7] = f" {data['status']} "
                        line = '|'.join(new_parts)
        
        new_lines.append(line)
        i += 1
    
    # Write updated content
    md_file.write_text('\n'.join(new_lines))
    print(f"Updated {md_file}")
    print(f"Total results found: {len(results)}")
    for key, data in sorted(results.items()):
        print(f"  {key}: RMSE={data['rmse']:.4f}, Epoch={data['epoch']}, Status={data['status']}")

if __name__ == "__main__":
    results = load_rmse_data()
    update_markdown_file(results)
