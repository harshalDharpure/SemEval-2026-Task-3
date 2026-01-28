#!/usr/bin/env python3
"""
Train improved VA-RoBERTa model with:
- Arousal-focused architecture
- Weighted loss function
- Hyperparameter tuning
- Support for base and large models
"""
import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent / 'pretraining'))
from pretrain import load_jsonl, process_data, VADataset

# Import improved model
sys.path.append(str(Path(__file__).parent))
from improved_model import ImprovedVARoBERTaModel

class WeightedMSELoss(nn.Module):
    """Weighted MSE Loss with higher weight for arousal"""
    def __init__(self, arousal_weight=1.5):
        super().__init__()
        self.arousal_weight = arousal_weight
        self.mse = nn.MSELoss()
    
    def forward(self, pred_valence, pred_arousal, true_valence, true_arousal):
        loss_v = self.mse(pred_valence, true_valence)
        loss_a = self.mse(pred_arousal, true_arousal) * self.arousal_weight
        return loss_v + loss_a, loss_v, loss_a

def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, scaler=None):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_loss_v = 0
    total_loss_a = 0
    use_amp = scaler is not None
    
    for batch in tqdm(dataloader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        valence = batch['valence'].to(device)
        arousal = batch['arousal'].to(device)
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.cuda.amp.autocast():
                pred_valence, pred_arousal = model(input_ids, attention_mask)
                loss, loss_v, loss_a = criterion(pred_valence, pred_arousal, valence, arousal)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_valence, pred_arousal = model(input_ids, attention_mask)
            loss, loss_v, loss_a = criterion(pred_valence, pred_arousal, valence, arousal)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        if scheduler:
            scheduler.step()
        
        total_loss += loss.item()
        total_loss_v += loss_v.item()
        total_loss_a += loss_a.item()
    
    return total_loss / len(dataloader), total_loss_v / len(dataloader), total_loss_a / len(dataloader)

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    total_loss_v = 0
    total_loss_a = 0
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
            loss, loss_v, loss_a = criterion(pred_valence, pred_arousal, valence, arousal)
            
            total_loss += loss.item()
            total_loss_v += loss_v.item()
            total_loss_a += loss_a.item()
            
            all_valence_pred.extend(pred_valence.cpu().numpy())
            all_valence_true.extend(valence.cpu().numpy())
            all_arousal_pred.extend(pred_arousal.cpu().numpy())
            all_arousal_true.extend(arousal.cpu().numpy())
    
    from sklearn.metrics import mean_squared_error
    avg_loss = total_loss / len(dataloader)
    rmse_v = np.sqrt(mean_squared_error(all_valence_true, all_valence_pred))
    rmse_a = np.sqrt(mean_squared_error(all_arousal_true, all_arousal_pred))
    rmse = (rmse_v + rmse_a) / 2
    
    return avg_loss, rmse, rmse_v, rmse_a

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Train improved VA-RoBERTa model')
    parser.add_argument('--config', type=str, required=True, help='Path to config JSON file')
    parser.add_argument('--data_dir', type=str, required=True, help='Training data directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--lang', type=str, required=True, help='Language code (eng, rus, ukr)')
    parser.add_argument('--domain', type=str, default='restaurant', help='Domain')
    parser.add_argument('--pretrained_model', type=str, default=None, help='Path to pretrained model (optional)')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # Determine which config to use
    use_large = 'large' in args.output_dir.lower() or '--large' in sys.argv
    if use_large:
        model_config = config['large_model_config']
        print("Using LARGE model configuration")
    else:
        model_config = config['base_model_config']
        print("Using BASE model configuration")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("Loading training data...")
    # Try multiple file patterns
    data_file_patterns = [
        os.path.join(args.data_dir, args.lang, f"{args.lang}_{args.domain}_train_alltasks_train_80.jsonl"),
        os.path.join(args.data_dir, args.lang, f"{args.lang}_{args.domain}_train_task1_train_80.jsonl"),
        os.path.join(args.data_dir, args.lang, f"{args.lang}_{args.domain}_train_alltasks.jsonl"),
        os.path.join(args.data_dir, args.lang, f"{args.lang}_{args.domain}_train_task1.jsonl"),
    ]
    
    data_file = None
    for pattern in data_file_patterns:
        if os.path.exists(pattern):
            data_file = pattern
            break
    
    if not data_file:
        print(f"Error: Data file not found. Tried:")
        for pattern in data_file_patterns:
            print(f"  {pattern}")
        return
    
    jsonl_data = load_jsonl(data_file)
    all_data = process_data(jsonl_data)
    
    # Split train/val (90/10)
    split_idx = int(0.9 * len(all_data))
    train_data = all_data[:split_idx]
    val_data = all_data[split_idx:]
    
    print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")
    
    # Initialize tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_config['model_name'])
    model = ImprovedVARoBERTaModel(
        model_config['model_name'],
        dropout=model_config['dropout'],
        fc_dropout=model_config['fc_dropout'],
        arousal_weight=model_config['arousal_weight']
    )
    
    # Load pretrained model if provided
    if args.pretrained_model and os.path.exists(args.pretrained_model):
        print(f"Loading pretrained model from {args.pretrained_model}")
        checkpoint = torch.load(args.pretrained_model, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.model.load_state_dict(checkpoint, strict=False)
    
    model = model.to(device)
    
    # Create datasets
    train_dataset = VADataset(train_data, tokenizer, model_config['max_len'])
    val_dataset = VADataset(val_data, tokenizer, model_config['max_len'])
    
    train_loader = DataLoader(train_dataset, batch_size=model_config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=model_config['batch_size'], shuffle=False)
    
    # Setup training
    criterion = WeightedMSELoss(arousal_weight=model_config['arousal_weight'])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=model_config['learning_rate'],
        weight_decay=model_config['weight_decay']
    )
    
    total_steps = len(train_loader) * model_config['epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=model_config['warmup_steps'],
        num_training_steps=total_steps
    )
    
    # Mixed precision
    scaler = None
    if device.type == 'cuda':
        from torch.cuda.amp import GradScaler
        scaler = GradScaler()
    
    # Training loop
    best_rmse = float('inf')
    patience_counter = 0
    results = []
    
    print("\nStarting training...")
    for epoch in range(model_config['epochs']):
        print(f"\nEpoch {epoch+1}/{model_config['epochs']}")
        
        train_loss, train_loss_v, train_loss_a = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, scaler
        )
        
        val_loss, val_rmse, val_rmse_v, val_rmse_a = validate(
            model, val_loader, criterion, device
        )
        
        print(f"Train Loss: {train_loss:.4f} (V: {train_loss_v:.4f}, A: {train_loss_a:.4f})")
        print(f"Val Loss: {val_loss:.4f}, Val RMSE: {val_rmse:.4f} (V: {val_rmse_v:.4f}, A: {val_rmse_a:.4f})")
        
        results.append({
            'epoch': epoch + 1,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'val_rmse': float(val_rmse),
            'val_rmse_v': float(val_rmse_v),
            'val_rmse_a': float(val_rmse_a)
        })
        
        # Save best model
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            patience_counter = 0
            best_model_path = os.path.join(args.output_dir, 'best_model.pth')
            torch.save(model.state_dict(), best_model_path)
            print(f"  ✓ Saved best model (RMSE: {best_rmse:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= model_config['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Save results
    results_file = os.path.join(args.output_dir, 'training_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'config': model_config,
            'best_rmse': float(best_rmse),
            'results': results
        }, f, indent=2)
    
    print(f"\nTraining completed. Best RMSE: {best_rmse:.4f}")
    print(f"Results saved to: {results_file}")

if __name__ == '__main__':
    main()
