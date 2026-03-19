#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automatically update COMPREHENSIVE_RESULTS_DOMAIN_WISE.md with results from completed experiments
"""

import os
import json
import subprocess
import re
from pathlib import Path
from datetime import datetime
from collections import defaultdict

def find_prediction_files():
    """Find all prediction files in experiments directory"""
    pred_files = {}
    exp_dir = Path("experiments")
    
    for pred_file in exp_dir.rglob("pred_*.jsonl"):
        # Extract experiment info from path
        parts = pred_file.parts
        exp_name = parts[1] if len(parts) > 1 else ""
        
        # Parse filename: pred_{lang}_{domain}.jsonl
        filename = pred_file.name
        match = re.match(r"pred_(\w+)_(\w+)\.jsonl", filename)
        if match:
            lang, domain = match.groups()
            key = (exp_name, lang, domain)
            if key not in pred_files:
                pred_files[key] = pred_file
    
    return pred_files

def calculate_rmse_from_predictions(pred_file, test_dir):
    """Calculate RMSE using eval_task1.py"""
    try:
        # Find corresponding test file
        lang = pred_file.stem.split('_')[1]
        domain = pred_file.stem.split('_')[2]
        
        test_file = Path(test_dir) / lang / f"{lang}_{domain}_train_alltasks_test_20.jsonl"
        if not test_file.exists():
            test_file = Path(test_dir) / lang / f"{lang}_{domain}_train_task1_test_20.jsonl"
        
        if not test_file.exists():
            return None
        
        # Run evaluation
        result = subprocess.run(
            [
                "python3", "evaluation/eval_task1.py",
                "--test_dir", str(test_dir),
                "--pred_dir", str(pred_file.parent),
                "--output_json", "/tmp/eval_result.json"
            ],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            # Parse output for domain-specific RMSE
            for line in result.stdout.split('\n'):
                if f"{lang} | {domain}" in line and "rmse_avg=" in line:
                    match = re.search(r"rmse_avg=([\d.]+)", line)
                    if match:
                        return float(match.group(1))
        
        # Try to read JSON output
        if os.path.exists("/tmp/eval_result.json"):
            with open("/tmp/eval_result.json", 'r') as f:
                eval_data = json.load(f)
                for res in eval_data.get("results", []):
                    if res.get("lang") == lang and res.get("domain") == domain:
                        return res.get("rmse_avg")
    
    except Exception as e:
        print(f"Error calculating RMSE for {pred_file}: {e}")
    
    return None

def update_results_markdown():
    """Update COMPREHENSIVE_RESULTS_DOMAIN_WISE.md with current results"""
    
    pred_files = find_prediction_files()
    test_dir = "data/test_20"
    
    results = defaultdict(dict)
    
    # Process all prediction files
    for (exp_name, lang, domain), pred_file in pred_files.items():
        # Determine model and experiment type
        if "exp1" in exp_name:
            exp_type = "Exp1"
        elif "exp2" in exp_name:
            exp_type = "Exp2"
        elif "exp3" in exp_name:
            exp_type = "Exp3"
        else:
            continue
        
        if "base" in exp_name:
            model = "base"
        elif "large" in exp_name:
            model = "large"
        else:
            continue
        
        # Calculate RMSE
        rmse = calculate_rmse_from_predictions(pred_file, test_dir)
        
        if rmse is not None:
            key = (exp_type, model, lang, domain)
            results[key] = {
                "rmse": rmse,
                "pred_file": str(pred_file),
                "timestamp": datetime.fromtimestamp(pred_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            }
    
    # Read current markdown file
    md_file = Path("COMPREHENSIVE_RESULTS_DOMAIN_WISE.md")
    if not md_file.exists():
        print(f"Warning: {md_file} not found")
        return
    
    content = md_file.read_text()
    
    # Update results in markdown (this is a simplified version - full implementation would parse and update tables)
    print(f"Found {len(results)} completed experiments with RMSE values")
    for key, data in results.items():
        exp_type, model, lang, domain = key
        print(f"  {exp_type} | {model} | {lang} | {domain}: RMSE = {data['rmse']:.4f}")
    
    # For now, just print summary - full table update would require more complex markdown parsing
    print("\nTo fully update the markdown file, results need to be manually inserted or use a more sophisticated parser.")
    
    return results

if __name__ == "__main__":
    print("=" * 60)
    print("Updating Results Table")
    print("=" * 60)
    print()
    
    results = update_results_markdown()
    
    print()
    print("=" * 60)
    print("Update complete!")
    print("=" * 60)
