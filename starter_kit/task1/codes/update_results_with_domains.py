#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Update COMPREHENSIVE_RESULTS_DOMAIN_WISE.md to include domain names in tables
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
        for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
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
                                            'status': '✅ COMPLETE',
                                            'domain': domain
                                        }
                        except:
                            pass
    
    # Experiment 2
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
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
                                            'status': '✅ COMPLETE',
                                            'domain': domain
                                        }
                        except:
                            pass
    
    # Experiment 3
    for model in ['base', 'large']:
        for lang in ['eng', 'rus', 'ukr', 'jpn', 'tat', 'zho']:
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
                                            'status': '✅ COMPLETE',
                                            'domain': domain
                                        }
                        except:
                            pass
    
    return results

def update_markdown_with_domains(results):
    """Update markdown file to include domain names in table headers"""
    md_file = Path("COMPREHENSIVE_RESULTS_DOMAIN_WISE.md")
    
    if not md_file.exists():
        print(f"Error: {md_file} not found!")
        return
    
    content = md_file.read_text()
    
    # Update table headers to include Domain column
    # Pattern: | Model | Language | RMSE | ...
    # Replace with: | Model | Language | Domain | RMSE | ...
    
    old_header = "| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |"
    new_header = "| Model | Language | Domain | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |"
    content = content.replace(old_header, new_header)
    
    # Update separator line
    old_sep = "|-------|----------|------|--------------|--------------|------------|--------|"
    new_sep = "|-------|----------|--------|------|--------------|--------------|------------|--------|"
    content = content.replace(old_sep, new_sep)
    
    # Update all table rows to include domain
    # For each experiment section, update rows based on domain context
    
    lines = content.split('\n')
    new_lines = []
    current_domain = None
    current_exp = None
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Detect domain section
        if '### Restaurant Domain' in line:
            current_domain = 'restaurant'
        elif '### Laptop Domain' in line:
            current_domain = 'laptop'
        elif '### Finance Domain' in line:
            current_domain = 'finance'
        elif '### Hotel Domain' in line:
            current_domain = 'hotel'
        
        # Detect experiment
        if '#### Experiment 1' in line:
            current_exp = 1
        elif '#### Experiment 2' in line:
            current_exp = 2
        elif '#### Experiment 3' in line:
            current_exp = 3
        
        # Update table rows
        if '|' in line and ('base' in line.lower() or 'large' in line.lower()) and current_domain and current_exp:
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 8:  # Old format: | model | lang | rmse | ... |
                model = parts[1].strip()
                lang = parts[2].strip()
                
                # Check if domain column already exists
                if len(parts) == 9:  # Already has domain
                    new_lines.append(line)
                    i += 1
                    continue
                
                # Get RMSE value
                rmse_val = parts[3].strip() if len(parts) > 3 else '-'
                valence_rmse = parts[4].strip() if len(parts) > 4 else '-'
                arousal_rmse = parts[5].strip() if len(parts) > 5 else '-'
                epoch = parts[6].strip() if len(parts) > 6 else '-'
                status = parts[7].strip() if len(parts) > 7 else '⏳ PENDING'
                
                # Check if we have result for this combination
                key = f"exp{current_exp}_{model}_{lang}_{current_domain}"
                if key in results:
                    rmse_val = f"{results[key]['rmse']:.4f}"
                    epoch = str(results[key]['epoch'])
                    status = results[key]['status']
                
                # Create new line with domain
                new_line = f"| {model} | {lang} | {current_domain} | {rmse_val} | {valence_rmse} | {arousal_rmse} | {epoch} | {status} |"
                new_lines.append(new_line)
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)
        
        i += 1
    
    # Write updated content
    md_file.write_text('\n'.join(new_lines))
    print(f"Updated {md_file} with domain names")
    print(f"Total results: {len(results)}")

if __name__ == "__main__":
    results = load_rmse_data()
    update_markdown_with_domains(results)
