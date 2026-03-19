#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create best submission zip file using the best performing models

Based on results:
- Restaurant domain (eng, rus, ukr): Exp3 base model
  - eng: 0.5854 RMSE
  - rus: 0.4699 RMSE (BEST!)
  - ukr: 0.5191 RMSE
"""

import os
import shutil
import zipfile
from pathlib import Path

# Best model configuration based on results
BEST_MODELS = {
    'eng_restaurant': {
        'exp': 'exp3_pretrain_finetune_base_language_specific_eng_finetune',
        'rmse': 0.5854
    },
    'rus_restaurant': {
        'exp': 'exp3_pretrain_finetune_base_language_specific_rus_finetune',
        'rmse': 0.4699
    },
    'ukr_restaurant': {
        'exp': 'exp3_pretrain_finetune_base_language_specific_ukr_finetune',
        'rmse': 0.5191
    }
}

def find_best_prediction_file(lang, domain):
    """Find the best prediction file for a language-domain combination"""
    key = f"{lang}_{domain}"
    if key not in BEST_MODELS:
        return None
    
    exp_name = BEST_MODELS[key]['exp']
    exp_path = Path(f"experiments/{exp_name}/subtask_1")
    
    # Try original format first
    pred_file = exp_path / f"pred_{lang}_{domain}.jsonl"
    if pred_file.exists():
        return str(pred_file)
    
    # Try converted format
    converted_file = exp_path / "_converted" / f"pred_{lang}_{domain}.jsonl"
    if converted_file.exists():
        return str(converted_file)
    
    return None

def create_best_submission(output_dir="submission_best", output_zip="submission_best.zip"):
    """Create submission with best performing models"""
    
    print(f"\n{'='*90}")
    print("Creating Best Submission Zip File")
    print(f"{'='*90}\n")
    
    # Create output directory
    output_path = Path(output_dir)
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir()
    
    subtask_dir = output_path / "subtask_1"
    subtask_dir.mkdir()
    
    print("📋 Finding best prediction files...\n")
    
    files_found = []
    files_missing = []
    
    # Find best files for restaurant domain
    for lang in ['eng', 'rus', 'ukr']:
        domain = 'restaurant'
        pred_file = find_best_prediction_file(lang, domain)
        
        if pred_file:
            filename = f"pred_{lang}_{domain}.jsonl"
            dest_path = subtask_dir / filename
            shutil.copy2(pred_file, dest_path)
            
            rmse = BEST_MODELS[f"{lang}_{domain}"]['rmse']
            print(f"  ✅ {filename} (RMSE: {rmse:.4f})")
            print(f"     Source: {pred_file}")
            files_found.append((lang, domain, rmse))
        else:
            print(f"  ❌ pred_{lang}_{domain}.jsonl - NOT FOUND")
            files_missing.append((lang, domain))
    
    if files_missing:
        print(f"\n⚠️  Warning: {len(files_missing)} files not found!")
        return False
    
    # Create zip file
    print(f"\n📦 Creating zip file: {output_zip}")
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file_path in subtask_dir.glob("pred_*.jsonl"):
            arcname = f"subtask_1/{file_path.name}"
            zipf.write(file_path, arcname)
            print(f"    Added: {arcname}")
    
    # Verify zip file
    zip_size = os.path.getsize(output_zip) / (1024 * 1024)  # MB
    
    print(f"\n✅ Best submission zip created successfully!")
    print(f"   File: {output_zip}")
    print(f"   Size: {zip_size:.2f} MB")
    print(f"\n📊 Best Model Performance:")
    for lang, domain, rmse in files_found:
        print(f"   {lang} {domain}: RMSE = {rmse:.4f}")
    
    avg_rmse = sum(rmse for _, _, rmse in files_found) / len(files_found)
    print(f"\n   Average RMSE: {avg_rmse:.4f}")
    print(f"   Model: Experiment 3 (VA-xlm-Roberta-base + Fine-tuning)")
    
    return True

if __name__ == '__main__':
    success = create_best_submission()
    if success:
        print(f"\n{'='*90}")
        print("✅ Best submission zip file ready!")
        print(f"   Upload this file to the competition platform: submission_best.zip")
        print(f"{'='*90}\n")
    else:
        print(f"\n❌ Failed to create best submission zip file")
