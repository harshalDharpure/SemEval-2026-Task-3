#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate predictions for official dev/test files for Task 1 submission
Loads fine-tuned models and generates predictions for all aspects in the official dev files
"""

import os
import json
import argparse
import torch
from transformers import AutoTokenizer
import sys

# Add pretraining to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'pretraining'))
from pretrain import VARoBERTaModel, VADataset, process_data, load_jsonl, set_seed

# Configuration
class CFG:
    max_len = 192
    batch_size = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

set_seed(42)

def load_model(model_path, base_model_name):
    """Load fine-tuned model from checkpoint"""
    print(f"Loading model from {model_path}...")
    model = VARoBERTaModel(base_model_name)
    
    checkpoint = torch.load(model_path, map_location=CFG.device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(CFG.device)
    model.eval()
    return model

def predict_aspects(model, tokenizer, text, aspects, device):
    """Predict VA scores for multiple aspects in a text"""
    predictions = []
    
    # Process each aspect separately
    for aspect in aspects:
        # Format: "aspect [SEP] text"
        input_text = f"{aspect} [SEP] {text}"
        
        # Tokenize
        encoded = tokenizer(
            input_text,
            max_length=CFG.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        # Predict
        with torch.no_grad():
            pred_valence, pred_arousal = model(input_ids, attention_mask)
        
        v = float(pred_valence.cpu().numpy()[0])
        a = float(pred_arousal.cpu().numpy()[0])
        
        # Clamp values to valid range [1.00, 9.00] and round to 2 decimals
        v = max(1.0, min(9.0, round(v, 2)))
        a = max(1.0, min(9.0, round(a, 2)))
        
        predictions.append({
            'Aspect': aspect,
            'VA': f"{v:.2f}#{a:.2f}"
        })
    
    return predictions

def process_dev_file(dev_file_path, model, tokenizer, device):
    """Process official dev file and generate predictions"""
    print(f"Processing {dev_file_path}...")
    
    # Load dev data
    dev_data = load_jsonl(dev_file_path)
    
    predictions = []
    
    for entry in dev_data:
        entry_id = entry['ID']
        text = entry['Text']
        aspects = entry.get('Aspect', [])
        
        # Generate predictions for all aspects
        aspect_va = predict_aspects(model, tokenizer, text, aspects, device)
        
        # Create prediction entry
        pred_entry = {
            'ID': entry_id,
            'Text': text,
            'Aspect_VA': aspect_va
        }
        
        predictions.append(pred_entry)
    
    print(f"Generated {len(predictions)} predictions")
    return predictions

def main():
    parser = argparse.ArgumentParser(description='Generate predictions for official dev/test files')
    parser.add_argument('--dev_file', type=str, required=True, help='Path to official dev file')
    parser.add_argument('--model_path', type=str, required=True, help='Path to fine-tuned model checkpoint')
    parser.add_argument('--base_model', type=str, default='xlm-roberta-base', help='Base model name')
    parser.add_argument('--output_file', type=str, required=True, help='Output prediction file path')
    
    args = parser.parse_args()
    
    # Load model and tokenizer
    model = load_model(args.model_path, args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    
    # Generate predictions
    predictions = process_dev_file(args.dev_file, model, tokenizer, CFG.device)
    
    # Save predictions
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + '\n')
    
    print(f"Predictions saved to {args.output_file}")
    print(f"Total predictions: {len(predictions)}")

if __name__ == '__main__':
    main()
