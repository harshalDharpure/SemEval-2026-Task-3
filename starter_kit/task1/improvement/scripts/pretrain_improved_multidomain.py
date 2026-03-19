#!/usr/bin/env python3
"""
Improved Multi-Domain Pretraining Script
Uses improved arousal-focused architecture
"""
import os
import sys
import json
import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import mean_squared_error

# Import improved model
sys.path.append(str(Path(__file__).parent))
from improved_model import ImprovedVARoBERTaModel

def load_jsonl(file_path):
    """Load JSONL file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def process_data(jsonl_data):
    """Process JSONL data into training format"""
    all_data = []
    for record in jsonl_data:
        for aspect_va in record.get('Aspect_VA', []):
            all_data.append({
                'Text': record['Text'],
                'Aspect': aspect_va['Aspect'],
                'Valence': aspect_va['Valence'],
                'Arousal': aspect_va['Arousal']
            })
    return all_data

class VADataset(Dataset):
    def __init__(self, data, tokenizer, max_len=192):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item['Text']
        aspect = item['Aspect']
        valence = item['Valence']
        arousal = item['Arousal']
        
        input_text = f"{aspect} [SEP] {text}"
        encoded = self.tokenizer(
            input_text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoded['input_ids'].squeeze(),
            'attention_mask': encoded['attention_mask'].squeeze(),
            'valence': torch.tensor(valence, dtype=torch.float),
            'arousal': torch.tensor(arousal, dtype=torch.float)
        }

class WeightedMSELoss(nn.Module):
    def __init__(self, arousal_weight=1.5):
        super().__init__()
        self.arousal_weight = arousal_weight
        self.mse = nn.MSELoss()
    
    def forward(self, pred_valence, pred_arousal, true_valence, true_arousal):
        loss_v = self.mse(pred_valence, true_valence)
        loss_a = self.mse(pred_arousal, true_arousal) * self.arousal_weight
        return loss_v + loss_a

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_files', nargs='+', required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='xlm-roberta-base')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=1.5e-5)
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load all data
    all_data = []
    for data_file in args.data_files:
        print(f"Loading {data_file}...")
        jsonl_data = load_jsonl(data_file)
        processed = process_data(jsonl_data)
        all_data.extend(processed)
        print(f"  Loaded {len(processed)} samples")
    
    print(f"Total samples: {len(all_data)}")
    
    # Split train/val
    split_idx = int(0.9 * len(all_data))
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]
    
    # Initialize model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = ImprovedVARoBERTaModel(
        args.model_name,
        dropout=0.1,
        fc_dropout=0.2,
        arousal_weight=1.5
    ).to(device)
    
    # Create datasets
    train_dataset = VADataset(train_data, tokenizer, 192)
    val_dataset = VADataset(val_data, tokenizer, 192)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Setup training
    criterion = WeightedMSELoss(arousal_weight=1.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)
    
    scaler = None
    if device.type == 'cuda':
        from torch.cuda.amp import GradScaler
        scaler = GradScaler()
    
    # Training loop
    best_rmse = float('inf')
    os.makedirs(args.output_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            valence = batch['valence'].to(device)
            arousal = batch['arousal'].to(device)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.cuda.amp.autocast():
                    pred_v, pred_a = model(input_ids, attention_mask)
                    loss, _, _ = criterion(pred_v, pred_a, valence, arousal)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred_v, pred_a = model(input_ids, attention_mask)
                loss, _, _ = criterion(pred_v, pred_a, valence, arousal)
                loss.backward()
                optimizer.step()
            
            scheduler.step()
            total_loss += loss.item()
        
        # Validate
        model.eval()
        all_v_pred, all_v_true = [], []
        all_a_pred, all_a_true = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                valence = batch['valence'].to(device)
                arousal = batch['arousal'].to(device)
                
                pred_v, pred_a = model(input_ids, attention_mask)
                
                all_v_pred.extend(pred_v.cpu().numpy())
                all_v_true.extend(valence.cpu().numpy())
                all_a_pred.extend(pred_a.cpu().numpy())
                all_a_true.extend(arousal.cpu().numpy())
        
        rmse_v = np.sqrt(mean_squared_error(all_v_true, all_v_pred))
        rmse_a = np.sqrt(mean_squared_error(all_a_true, all_a_pred))
        rmse = (rmse_v + rmse_a) / 2
        
        print(f"Epoch {epoch+1}: Loss={total_loss/len(train_loader):.4f}, Val RMSE={rmse:.4f} (V:{rmse_v:.4f}, A:{rmse_a:.4f})")
        
        if rmse < best_rmse:
            best_rmse = rmse
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pth'))
            print(f"  ✓ Saved best model (RMSE: {best_rmse:.4f})")
    
    print(f"\nPretraining completed. Best RMSE: {best_rmse:.4f}")

if __name__ == '__main__':
    main()
