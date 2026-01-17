#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main Pipeline Script
Runs the complete pipeline: data splitting -> pretraining -> fine-tuning
"""

import os
import sys
import subprocess
import argparse

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"Error: Error: {description} failed!")
        sys.exit(1)
    print(f" {description} completed!")

def main():
    parser = argparse.ArgumentParser(description='Run complete training pipeline')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory with original training data')
    parser.add_argument('--pretrain_langs', nargs='+', default=['eng', 'jpn', 'rus', 'ukr'], help='Languages for pretraining (English, Japanese, Russian, Ukrainian)')
    parser.add_argument('--finetune_lang', type=str, default='eng', help='Language for fine-tuning')
    parser.add_argument('--domains', nargs='+', default=['restaurant', 'laptop'], help='Domains to fine-tune on')
    parser.add_argument('--model_name', type=str, default='xlm-roberta-base', help='Base model name')
    
    args = parser.parse_args()
    
    # Step 1: Split dataset
    print("\n" + "="*60)
    print("STEP 1: Dataset Splitting")
    print("="*60)
    split_cmd = [
        sys.executable, 'data/split_dataset.py',
        '--input_dir', args.data_dir,
        '--output_dir', 'data',
        '--languages'] + args.pretrain_langs
    
    run_command(split_cmd, "Dataset splitting")
    
    # Step 2: Pretraining
    print("\n" + "="*60)
    print("STEP 2: Pretraining Multilingual Model")
    print("="*60)
    pretrain_cmd = [
        sys.executable, 'pretraining/pretrain.py',
        '--data_dir', 'data/train_80',
        '--output_dir', 'pretraining/models',
        '--languages'] + args.pretrain_langs + [
        '--model_name', args.model_name
    ]
    
    run_command(pretrain_cmd, "Pretraining")
    
    # Step 3: Fine-tuning
    print("\n" + "="*60)
    print("STEP 3: Fine-tuning on Target Language")
    print("="*60)
    finetune_cmd = [
        sys.executable, 'finetuning/finetune.py',
        '--pretrained_model_dir', 'pretraining/models',
        '--data_dir', 'data/train_80',
        '--test_data_dir', 'data/test_20',
        '--output_dir', 'finetuning/models',
        '--lang', args.finetune_lang,
        '--model_name', args.model_name,
        '--domains'] + args.domains
    
    run_command(finetune_cmd, "Fine-tuning")
    
    # Move predictions to predictions folder
    print("\n" + "="*60)
    print("STEP 4: Organizing Predictions")
    print("="*60)
    pred_source = 'finetuning/models/subtask_1'
    pred_dest = 'predictions'
    if os.path.exists(pred_source):
        os.makedirs(pred_dest, exist_ok=True)
        import shutil
        for file in os.listdir(pred_source):
            if file.endswith('.jsonl'):
                shutil.move(
                    os.path.join(pred_source, file),
                    os.path.join(pred_dest, file)
                )
        print(f" Predictions moved to {pred_dest}/")
    
    print("\n" + "="*60)
    print(" Pipeline completed successfully!")
    print("="*60)
    print("\nOutput locations:")
    print(f"  - Pretrained models: pretraining/models/")
    print(f"  - Fine-tuned models: finetuning/models/")
    print(f"  - Predictions: predictions/")

if __name__ == "__main__":
    main()
