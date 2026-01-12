#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-tuning Script for VA-RoBERTa Model
Fine-tunes pretrained model on English data and generates predictions
"""

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, AutoConfig
from tqdm import tqdm
import numpy as np
from sklearn.metrics import mean_squared_error

# Import model from pretraining
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../pretraining'))
from pretrain import VARoBERTaModel, VADataset, process_data, load_jsonl, set_seed

# Configuration
class CFG:
    max_len = 192
    batch_size = 4
    epochs = 5
    lr = 1.5e-5
    dropout = 0.1
    fc_dropout = 0.3
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    early_stopping_patience = 3

set_seed(CFG.seed)

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    for batch in tqdm(dataloader, desc="Fine-tuning"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        valence = batch['valence'].to(device)
        arousal = batch['arousal'].to(device)
        
        optimizer.zero_grad()
        pred_valence, pred_arousal = model(input_ids, attention_mask)
        
        loss_v = criterion(pred_valence, valence)
        loss_a = criterion(pred_arousal, arousal)
        loss = loss_v + loss_a
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    all_valence_pred = []
    all_valence_true = []
    all_arousal_pred = []
    all_arousal_true = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            valence = batch['valence'].to(device)
            arousal = batch['arousal'].to(device)
            
            pred_valence, pred_arousal = model(input_ids, attention_mask)
            
            loss_v = criterion(pred_valence, valence)
            loss_a = criterion(pred_arousal, arousal)
            loss = loss_v + loss_a
            
            total_loss += loss.item()
            
            all_valence_pred.extend(pred_valence.cpu().numpy())
            all_valence_true.extend(valence.cpu().numpy())
            all_arousal_pred.extend(pred_arousal.cpu().numpy())
            all_arousal_true.extend(arousal.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    rmse_v = np.sqrt(mean_squared_error(all_valence_true, all_valence_pred))
    rmse_a = np.sqrt(mean_squared_error(all_arousal_true, all_arousal_pred))
    rmse = (rmse_v + rmse_a) / 2
    
    return avg_loss, rmse

def predict(model, dataloader, device):
    """Generate predictions"""
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            pred_valence, pred_arousal = model(input_ids, attention_mask)
            
            for v, a in zip(pred_valence.cpu().numpy(), pred_arousal.cpu().numpy()):
                predictions.append({
                    'valence': float(v),
                    'arousal': float(a)
                })
    
    return predictions

def main():
    parser = argparse.ArgumentParser(description='Fine-tune VA-RoBERTa on English data')
    parser.add_argument('--pretrained_model_dir', type=str, required=True, help='Directory with pretrained model')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory with training data')
    parser.add_argument('--test_data_dir', type=str, required=True, help='Directory with test data')
    parser.add_argument('--output_dir', type=str, default='./finetuning/models', help='Output directory')
    parser.add_argument('--lang', type=str, default='eng', help='Language to fine-tune on')
    parser.add_argument('--domains', nargs='+', default=['restaurant', 'laptop'], help='Domains to fine-tune on')
    parser.add_argument('--model_name', type=str, default='xlm-roberta-base', help='Base model name')
    
    args = parser.parse_args()
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    pred_dir = os.path.join(args.output_dir, 'subtask_1')
    os.makedirs(pred_dir, exist_ok=True)
    
    # Load pretrained model
    print("Loading pretrained model...")
    try:
        config = AutoConfig.from_pretrained(args.pretrained_model_dir)
        base_model_name = config.name_or_path if hasattr(config, 'name_or_path') else args.model_name
    except Exception:
        base_model_name = args.model_name
    
    model = VARoBERTaModel(base_model_name)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    model_path = os.path.join(args.pretrained_model_dir, "va_roberta_multilingual_best.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=CFG.device))
        print(f"✅ Loaded pretrained model: {model_path}")
    else:
        print(f"⚠️  Pretrained model not found: {model_path}")
        print("   Using base model instead")
    
    model = model.to(CFG.device)
    
    # Fine-tune on each domain
    for domain in args.domains:
        print(f"\n{'='*60}")
        print(f"Fine-tuning on {args.lang}_{domain}")
        print(f"{'='*60}")
        
        # Load training data
        train_file_patterns = [
            os.path.join(args.data_dir, args.lang, f"{args.lang}_{domain}_train_alltasks_train_80.jsonl"),
            os.path.join(args.data_dir, args.lang, f"{args.lang}_{domain}_train_task1_train_80.jsonl")
        ]
        train_file = None
        for pattern in train_file_patterns:
            if os.path.exists(pattern):
                train_file = pattern
                break
        
        if train_file is None:
            print(f"⚠️  Training file not found for {args.lang}_{domain}")
            continue
        
        # Load test data
        test_file_patterns = [
            os.path.join(args.test_data_dir, args.lang, f"{args.lang}_{domain}_train_alltasks_test_20.jsonl"),
            os.path.join(args.test_data_dir, args.lang, f"{args.lang}_{domain}_train_task1_test_20.jsonl")
        ]
        test_file = None
        for pattern in test_file_patterns:
            if os.path.exists(pattern):
                test_file = pattern
                break
        
        if test_file is None:
            print(f"⚠️  Test file not found for {args.lang}_{domain}")
            continue
        
        # Process data
        train_jsonl = load_jsonl(train_file)
        train_data = process_data(train_jsonl)
        
        test_jsonl = load_jsonl(test_file)
        test_data = process_data(test_jsonl)
        
        # Split train/val
        split_idx = int(0.9 * len(train_data))
        train_split = train_data[:split_idx]
        val_split = train_data[split_idx:]
        
        # Create datasets
        train_dataset = VADataset(train_split, tokenizer, CFG.max_len)
        val_dataset = VADataset(val_split, tokenizer, CFG.max_len)
        test_dataset = VADataset(test_data, tokenizer, CFG.max_len)
        
        train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=CFG.batch_size, shuffle=False)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr)
        
        # Training loop with early stopping
        best_rmse = float('inf')
        patience_counter = 0
        
        for epoch in range(CFG.epochs):
            print(f"\nEpoch {epoch+1}/{CFG.epochs}")
            train_loss = train_epoch(model, train_loader, criterion, optimizer, CFG.device)
            val_loss, val_rmse = validate(model, val_loader, criterion, CFG.device)
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val RMSE: {val_rmse:.4f}")
            
            # Save best model
            if val_rmse < best_rmse:
                best_rmse = val_rmse
                patience_counter = 0
                best_model_path = os.path.join(args.output_dir, f"va_roberta_{args.lang}_{domain}_best.pth")
                torch.save(model.state_dict(), best_model_path)
                print(f"✅ Saved best model (RMSE: {best_rmse:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= CFG.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Load best model for prediction
        best_model_path = os.path.join(args.output_dir, f"va_roberta_{args.lang}_{domain}_best.pth")
        model.load_state_dict(torch.load(best_model_path, map_location=CFG.device))
        
        # Generate predictions
        print(f"\nGenerating predictions for: {test_file}")
        predictions = predict(model, test_loader, CFG.device)
        
        # Save predictions in JSONL format
        output_file = os.path.join(pred_dir, f"pred_{args.lang}_{domain}.jsonl")
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, record in enumerate(test_jsonl):
                aspect_va_list = []
                for j, aspect_va in enumerate(record.get('Aspect_VA', [])):
                    pred = predictions[i * len(record.get('Aspect_VA', [])) + j]
                    aspect_va_list.append({
                        'Aspect': aspect_va['Aspect'],
                        'VA': f"{pred['valence']:.2f}#{pred['arousal']:.2f}"
                    })
                
                output_record = {
                    'ID': record['ID'],
                    'Text': record['Text'],
                    'Aspect_VA': aspect_va_list
                }
                f.write(json.dumps(output_record, ensure_ascii=False) + '\n')
        
        print(f"✅ Predictions saved: {output_file} ({len(predictions)} records)")
    
    print(f"\n{'='*60}")
    print(f"✅ Fine-tuning completed!")
    print(f"Predictions saved to: {pred_dir}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
