#!/usr/bin/env python3
"""
Script to track and update RMSE results from experiments
Extracts RMSE values from JSON result files and updates RMSE_RESULTS.md
"""

import os
import json
import glob
from datetime import datetime
from pathlib import Path

def extract_rmse_from_json(json_file):
    """Extract RMSE value from a results JSON file"""
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Try to get final_best_rmse
        if 'final_best_rmse' in data:
            return data['final_best_rmse']
        elif 'best_rmse' in data:
            return data['best_rmse']
        elif 'epochs_data' in data and len(data['epochs_data']) > 0:
            # Get best RMSE from epochs
            best_epoch = min(data['epochs_data'], key=lambda x: x.get('val_rmse', float('inf')))
            return best_epoch.get('val_rmse', None)
        return None
    except Exception as e:
        print(f"Error reading {json_file}: {e}")
        return None

def find_experiment_results():
    """Find all experiment result JSON files"""
    results = {}
    experiments_dir = Path("experiments")
    
    if not experiments_dir.exists():
        return results
    
    # Pattern: experiments/exp{num}_{type}_{model}_{data_structure}_{lang}/results/*.json
    for exp_dir in experiments_dir.iterdir():
        if not exp_dir.is_dir():
            continue
        
        exp_name = exp_dir.name
        results_dir = exp_dir / "results"
        
        if not results_dir.exists():
            continue
        
        # Find all JSON result files
        for json_file in results_dir.glob("*.json"):
            if "config" in json_file.name.lower():
                continue  # Skip config files
            
            rmse = extract_rmse_from_json(json_file)
            if rmse is not None:
                # Parse experiment details from directory name
                parts = exp_name.split('_')
                if len(parts) >= 4:
                    exp_num = parts[0]  # exp1, exp3, etc.
                    exp_type = parts[1]  # direct_finetune, pretrain_finetune, etc.
                    model_size = parts[2]  # large, xl, mdeberta
                    data_structure = parts[3]  # language_specific, multilingual_shuffled
                    lang = parts[4] if len(parts) > 4 else None
                    
                    # Extract domain from filename
                    domain = None
                    if 'restaurant' in json_file.name:
                        domain = 'restaurant'
                    elif 'laptop' in json_file.name:
                        domain = 'laptop'
                    elif 'finance' in json_file.name:
                        domain = 'finance'
                    elif 'hotel' in json_file.name:
                        domain = 'hotel'
                    
                    key = (exp_num, exp_type, model_size, data_structure, lang, domain)
                    if key not in results or results[key]['rmse'] > rmse:
                        results[key] = {
                            'rmse': rmse,
                            'file': str(json_file),
                            'timestamp': datetime.fromtimestamp(json_file.stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                        }
    
    return results

def generate_rmse_markdown(results):
    """Generate markdown file with RMSE results"""
    md_content = f"""# RMSE Results Summary

**Last Updated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This file is automatically updated by `track_rmse_results.py` script.

---

## Experiment 1: Direct Fine-tuning (No Pretraining)

### Large Model (FacebookAI/xlm-roberta-large)

| Language | Domain | RMSE | Status | Timestamp |
|----------|--------|------|--------|-----------|
"""
    
    # Group results by experiment and model
    exp1_large = [(k, v) for k, v in results.items() if k[0] == 'exp1' and k[2] == 'large']
    exp1_xl = [(k, v) for k, v in results.items() if k[0] == 'exp1' and k[2] == 'xl']
    exp1_mdeberta = [(k, v) for k, v in results.items() if k[0] == 'exp1' and k[2] == 'mdeberta']
    
    exp3_large = [(k, v) for k, v in results.items() if k[0] == 'exp3' and k[2] == 'large']
    exp3_xl = [(k, v) for k, v in results.items() if k[0] == 'exp3' and k[2] == 'xl']
    exp3_mdeberta = [(k, v) for k, v in results.items() if k[0] == 'exp3' and k[2] == 'mdeberta']
    
    # Helper function to add table rows
    def add_table_rows(md, items, model_name):
        if not items:
            md += f"| - | - | No results yet | Pending | - |\n"
            return md
        
        # Sort by language, then domain
        items.sort(key=lambda x: (x[0][4] or '', x[0][5] or ''))
        
        for (exp_num, exp_type, model_size, data_structure, lang, domain), data in items:
            lang_str = lang or 'all'
            domain_str = domain or 'all'
            rmse_str = f"{data['rmse']:.4f}" if isinstance(data['rmse'], (int, float)) else str(data['rmse'])
            status = "✅ Completed" if data['rmse'] is not None else "⏳ Running"
            md += f"| {lang_str} | {domain_str} | {rmse_str} | {status} | {data['timestamp']} |\n"
        return md
    
    # Experiment 1 - Large
    md_content = add_table_rows(md_content, exp1_large, "Large")
    
    md_content += "\n### XL Model (facebook/xlm-roberta-xl)\n\n"
    md_content += "| Language | Domain | RMSE | Status | Timestamp |\n"
    md_content += "|----------|--------|------|--------|-----------|\n"
    md_content = add_table_rows(md_content, exp1_xl, "XL")
    
    md_content += "\n### mDeBERTa Model (microsoft/mdeberta-v3-base)\n\n"
    md_content += "| Language | Domain | RMSE | Status | Timestamp |\n"
    md_content += "|----------|--------|------|--------|-----------|\n"
    md_content = add_table_rows(md_content, exp1_mdeberta, "mDeBERTa")
    
    md_content += "\n---\n\n## Experiment 3: Pretraining + Fine-tuning\n\n"
    md_content += "### Large Model (FacebookAI/xlm-roberta-large)\n\n"
    md_content += "| Language | Domain | RMSE | Status | Timestamp |\n"
    md_content += "|----------|--------|------|--------|-----------|\n"
    md_content = add_table_rows(md_content, exp3_large, "Large")
    
    md_content += "\n### XL Model (facebook/xlm-roberta-xl)\n\n"
    md_content += "| Language | Domain | RMSE | Status | Timestamp |\n"
    md_content += "|----------|--------|------|--------|-----------|\n"
    md_content = add_table_rows(md_content, exp3_xl, "XL")
    
    md_content += "\n### mDeBERTa Model (microsoft/mdeberta-v3-base)\n\n"
    md_content += "| Language | Domain | RMSE | Status | Timestamp |\n"
    md_content += "|----------|--------|------|--------|-----------|\n"
    md_content = add_table_rows(md_content, exp3_mdeberta, "mDeBERTa")
    
    md_content += f"""

---

## Summary Statistics

### Best RMSE by Model and Experiment

| Model | Experiment | Best RMSE | Language | Domain |
|-------|------------|-----------|----------|--------|
"""
    
    # Find best RMSE for each model/experiment combination
    model_exps = {}
    for (exp_num, exp_type, model_size, data_structure, lang, domain), data in results.items():
        key = (exp_num, model_size)
        if key not in model_exps or model_exps[key]['rmse'] > data['rmse']:
            model_exps[key] = {
                'rmse': data['rmse'],
                'lang': lang or 'all',
                'domain': domain or 'all'
            }
    
    for (exp_num, model_size), data in sorted(model_exps.items()):
        exp_name = "Exp1: Direct Fine-tune" if exp_num == 'exp1' else "Exp3: Pretrain+Fine-tune"
        model_name = model_size.upper()
        rmse_str = f"{data['rmse']:.4f}" if isinstance(data['rmse'], (int, float)) else str(data['rmse'])
        md_content += f"| {model_name} | {exp_name} | {rmse_str} | {data['lang']} | {data['domain']} |\n"
    
    md_content += "\n---\n\n*This file is automatically generated. Do not edit manually.*\n"
    
    return md_content

def main():
    print("Scanning for experiment results...")
    results = find_experiment_results()
    print(f"Found {len(results)} result files")
    
    print("Generating RMSE results markdown...")
    md_content = generate_rmse_markdown(results)
    
    output_file = "RMSE_RESULTS.md"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(md_content)
    
    print(f"✅ RMSE results saved to: {output_file}")

if __name__ == "__main__":
    main()
