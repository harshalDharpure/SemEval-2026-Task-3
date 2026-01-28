#!/usr/bin/env python3
"""
Generate predictions for official test/dev files for submission
Handles both trained languages (ENG, RUS, UKR) and zero-shot languages (TAT, JPN, ZHO)
"""
import os
import json
import torch
import argparse
from transformers import AutoTokenizer
import sys
sys.path.append('pretraining')
from pretrain import VARoBERTaModel, VADataset, load_jsonl
from torch.utils.data import DataLoader

def generate_predictions_for_file(model, tokenizer, test_file, output_file, device, max_len=192, batch_size=4):
    """Generate predictions for a test file"""
    print(f"Processing: {test_file}")
    
    # Load test data
    test_data = load_jsonl(test_file)
    
    # Process data - extract aspects
    processed_data = []
    for record in test_data:
        text = record['Text']
        # Extract aspects from Aspect_VA, Quadruplet, Triplet, or direct 'Aspect' field (official test format)
        aspects = []
        if 'Aspect' in record and isinstance(record['Aspect'], list):
            # Official test format: 'Aspect' is a direct list
            aspects = record['Aspect']
        elif 'Aspect_VA' in record:
            aspects = [item['Aspect'] for item in record.get('Aspect_VA', [])]
        elif 'Quadruplet' in record:
            aspects = [item['Aspect'] for item in record.get('Quadruplet', []) if item.get('Aspect') != 'NULL']
        elif 'Triplet' in record:
            aspects = [item['Aspect'] for item in record.get('Triplet', []) if item.get('Aspect') != 'NULL']
        
        # Create one entry per aspect
        for aspect in aspects:
            processed_data.append({
                'Text': text,
                'Aspect': aspect,
                'ID': record['ID'],
                'Valence': 5.0,  # Dummy value for inference (not used)
                'Arousal': 5.0   # Dummy value for inference (not used)
            })
    
    if not processed_data:
        print(f"  Warning: No aspects found in {test_file}")
        # Create empty predictions file
        with open(output_file, 'w') as f:
            for record in test_data:
                f.write(json.dumps({
                    'ID': record['ID'],
                    'Text': record['Text'],
                    'Aspect_VA': []
                }, ensure_ascii=False) + '\n')
        return
    
    # Create dataset
    dataset = VADataset(processed_data, tokenizer, max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # Generate predictions
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            pred_valence, pred_arousal = model(input_ids, attention_mask)
            
            for v, a in zip(pred_valence.cpu().numpy(), pred_arousal.cpu().numpy()):
                # Clamp to [1.0, 9.0] range
                v = max(1.0, min(9.0, float(v)))
                a = max(1.0, min(9.0, float(a)))
                predictions.append({
                    'valence': v,
                    'arousal': a
                })
    
    # Group predictions by ID
    pred_idx = 0
    output_data = {}
    for record in test_data:
        record_id = record['ID']
        text = record['Text']
        
        # Extract aspects
        aspects = []
        if 'Aspect' in record and isinstance(record['Aspect'], list):
            # Official test format: 'Aspect' is a direct list
            aspects = record['Aspect']
        elif 'Aspect_VA' in record:
            aspects = [item['Aspect'] for item in record.get('Aspect_VA', [])]
        elif 'Quadruplet' in record:
            aspects = [item['Aspect'] for item in record.get('Quadruplet', []) if item.get('Aspect') != 'NULL']
        elif 'Triplet' in record:
            aspects = [item['Aspect'] for item in record.get('Triplet', []) if item.get('Aspect') != 'NULL']
        
        aspect_va_list = []
        for aspect in aspects:
            if pred_idx < len(predictions):
                pred = predictions[pred_idx]
                aspect_va_list.append({
                    'Aspect': aspect,
                    'VA': f"{pred['valence']:.2f}#{pred['arousal']:.2f}"
                })
                pred_idx += 1
        
        output_data[record_id] = {
            'ID': record_id,
            'Text': text,
            'Aspect_VA': aspect_va_list
        }
    
    # Write output
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in test_data:
            record_id = record['ID']
            if record_id in output_data:
                f.write(json.dumps(output_data[record_id], ensure_ascii=False) + '\n')
            else:
                # Empty aspect list
                f.write(json.dumps({
                    'ID': record_id,
                    'Text': record['Text'],
                    'Aspect_VA': []
                }, ensure_ascii=False) + '\n')
    
    print(f"  Generated: {output_file} ({len(output_data)} records)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_file', required=True, help='Input test file')
    parser.add_argument('--output_file', required=True, help='Output prediction file')
    parser.add_argument('--model_path', required=True, help='Path to model checkpoint')
    parser.add_argument('--model_name', default='xlm-roberta-base', help='Base model name')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    # Load model
    print(f"Loading model from {args.model_path}")
    model = VARoBERTaModel(args.model_name)
    checkpoint = torch.load(args.model_path, map_location=args.device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model = model.to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Generate predictions
    generate_predictions_for_file(
        model, tokenizer, args.test_file, args.output_file, 
        args.device, batch_size=4
    )
