#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTA Training Script for DimABSA 2026 (Track A - Subtask 1)
Optimized for Leaderboard #1 Performance.

Features:
- Backbone: mDeBERTa-v3 (Superior to XLM-R for NLU)
- Strategy: 5-Fold Cross-Validation (Ensemble)
- Loss: Hybrid CCC (Concordance Correlation Coefficient) + MSE
- Regularization: FGM (Adversarial Training)
- Pooling: MeanMaxPooling for robust representation
- LR Schedule: Linear decay with Warmup
"""

import json
import re
import os
import zipfile
import argparse
import copy
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel, AutoConfig,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
from sklearn.model_selection import KFold

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
class CFG:
    seed = 42
    n_folds = 3            # 3-Fold Cross Validation (reduced for memory, can increase to 5 later)
    max_len = 128          # mDeBERTa handles context well, 128 usually sufficient
    batch_size = 2         # Adjust based on GPU VRAM (reduced for memory)
    accum_iter = 8         # Gradient Accumulation (effective batch = 16)
    epochs = 6
    lr = 2e-5
    min_lr = 1e-6
    weight_decay = 0.01
    warmup_ratio = 0.1
    dropout = 0.1
    fc_dropout = 0.2
    # Using XLM-RoBERTa-base (proven to work, can upgrade to large if needed)
    model_name = "xlm-roberta-base" 
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use cuda:0 (set via CUDA_VISIBLE_DEVICES)

# -----------------------------------------------------------------------------
# Utils & Reproducibility
# -----------------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(CFG.seed)

# -----------------------------------------------------------------------------
# Loss Functions (The Secret Sauce)
# -----------------------------------------------------------------------------
class CCCLoss(nn.Module):
    """
    Concordance Correlation Coefficient Loss.
    Optimizes for both absolute error and correlation simultaneously.
    Ideally suited for Valence/Arousal.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        # x: prediction, y: target
        vx = x - torch.mean(x)
        vy = y - torch.mean(y)
        rho = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-8)
        
        x_mean = torch.mean(x)
        y_mean = torch.mean(y)
        x_var = torch.var(x)
        y_var = torch.var(y)
        
        # CCC formula
        ccc = (2 * rho * torch.sqrt(x_var) * torch.sqrt(y_var)) / \
              (x_var + y_var + (x_mean - y_mean) ** 2 + 1e-8)
        return 1 - ccc

class HybridLoss(nn.Module):
    """Combination of MSE (for precision) and CCC (for correlation)"""
    def __init__(self, alpha=0.5):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ccc = CCCLoss()
        self.alpha = alpha # Weight for MSE

    def forward(self, pred, target):
        loss_mse = self.mse(pred, target)
        loss_ccc = self.ccc(pred, target)
        return self.alpha * loss_mse + (1 - self.alpha) * loss_ccc

# -----------------------------------------------------------------------------
# Adversarial Training (FGM)
# -----------------------------------------------------------------------------
class FGM:
    """Fast Gradient Method for Adversarial Training. Boosts generalization."""
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=1.0, emb_name='embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='embeddings'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}

# -----------------------------------------------------------------------------
# Data Processing
# -----------------------------------------------------------------------------
def load_jsonl(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def process_data(data):
    """Normalize data structure"""
    if 'Quadruplet' in data[0]:
        df = pd.json_normalize(data, 'Quadruplet', ['ID', 'Text'])
        df[['Valence', 'Arousal']] = df['VA'].str.split('#', expand=True).astype(float)
    elif 'Triplet' in data[0]:
        df = pd.json_normalize(data, 'Triplet', ['ID', 'Text'])
        df[['Valence', 'Arousal']] = df['VA'].str.split('#', expand=True).astype(float)
    elif 'Aspect_VA' in data[0]:
        df = pd.json_normalize(data, 'Aspect_VA', ['ID', 'Text'])
        df.rename(columns={df.columns[0]: "Aspect"}, inplace=True)
        df[['Valence', 'Arousal']] = df['VA'].str.split('#', expand=True).astype(float)
    elif 'Aspect' in data[0]:
        df = pd.json_normalize(data, 'Aspect', ['ID', 'Text'])
        df.rename(columns={df.columns[0]: "Aspect"}, inplace=True)
        df['Valence'] = 0.0
        df['Arousal'] = 0.0
    
    # Remove duplicates and cleanup
    df = df.drop_duplicates(subset=['ID', 'Aspect']).reset_index(drop=True)
    return df

class DimABSADataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df['Text'].values
        self.aspects = df['Aspect'].values
        self.labels = df[['Valence', 'Arousal']].values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        aspect = str(self.aspects[item])
        labels = self.labels[item]

        # Use tokenizer's dual sequence handling: [CLS] Text [SEP] Aspect [SEP]
        inputs = self.tokenizer(
            text,
            aspect,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        result = {
            'input_ids': inputs['input_ids'].flatten().long(),
            'attention_mask': inputs['attention_mask'].flatten().long(),
            'labels': torch.tensor(labels, dtype=torch.float)
        }
        # Token type ids (segment ids) - only if available
        if 'token_type_ids' in inputs and inputs['token_type_ids'] is not None:
            result['token_type_ids'] = inputs['token_type_ids'].flatten().long()
        return result

# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class DimABSAModel(nn.Module):
    def __init__(self, model_name, config_path=None, pretrained=False):
        super().__init__()
        if config_path is None:
            self.config = AutoConfig.from_pretrained(model_name)
            self.config.output_hidden_states = True
        else:
            self.config = torch.load(config_path)
            
        if pretrained:
            self.model = AutoModel.from_pretrained(model_name, config=self.config)
        else:
            self.model = AutoModel.from_config(self.config)
            
        self.fc_dropout = nn.Dropout(CFG.fc_dropout)
        self.fc = nn.Linear(self.config.hidden_size, self.config.hidden_size)
        self.layer_norm = nn.LayerNorm(self.config.hidden_size)
        
        # Separate Heads
        self.valence_head = nn.Linear(self.config.hidden_size, 1)
        self.arousal_head = nn.Linear(self.config.hidden_size, 1)
        self._init_weights(self.valence_head)
        self._init_weights(self.arousal_head)
        self._init_weights(self.fc)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()

    def feature(self, inputs):
        # Remove 'labels' if present (model doesn't need it)
        # Also ensure token_type_ids is only included if present
        model_inputs = {}
        for k, v in inputs.items():
            if k != 'labels':
                if k == 'token_type_ids' and v is not None and v.numel() > 0:
                    model_inputs[k] = v
                elif k != 'token_type_ids':
                    model_inputs[k] = v
        outputs = self.model(**model_inputs)
        last_hidden_states = outputs.last_hidden_state
        
        # Mean Pooling (more stable than CLS for regression)
        input_mask_expanded = inputs['attention_mask'].unsqueeze(-1).expand(last_hidden_states.size()).float()
        sum_embeddings = torch.sum(last_hidden_states * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1)
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        feature = sum_embeddings / sum_mask
        
        return feature

    def forward(self, inputs):
        feature = self.feature(inputs)
        feature = self.fc_dropout(feature)
        feature = self.fc(feature)
        feature = self.layer_norm(feature) # Normalize before head
        
        v_out = self.valence_head(feature)
        a_out = self.arousal_head(feature)
        
        return v_out, a_out

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def get_score(y_true, y_pred):
    """Calculate RMSE (Competition Metric)"""
    rmse_v = np.sqrt(np.mean((y_true[:, 0] - y_pred[:, 0])**2))
    rmse_a = np.sqrt(np.mean((y_true[:, 1] - y_pred[:, 1])**2))
    # Combined RMSE as per standard DimABSA formula
    return np.sqrt((rmse_v**2 + rmse_a**2)/2)

def inference_fn(test_loader, model, device):
    model.eval()
    preds = []
    tk0 = tqdm(test_loader, total=len(test_loader), desc="Inference", leave=False)
    for inputs in tk0:
        for k, v in inputs.items():
            if k != 'labels':
                inputs[k] = v.to(device)
        with torch.no_grad():
            v_out, a_out = model(inputs)
            # Clamp predictions to valid range [1, 9]
            v_out = torch.clamp(v_out, 1.0, 9.0)
            a_out = torch.clamp(a_out, 1.0, 9.0)
            
            batch_preds = torch.cat([v_out, a_out], dim=1)
            preds.append(batch_preds.cpu().numpy())
    return np.concatenate(preds)

def train_loop(folds, df, output_dir):
    """Main K-Fold Training Loop"""
    os.makedirs(output_dir, exist_ok=True)
    
    tokenizer = AutoTokenizer.from_pretrained(CFG.model_name)
    
    # Store Out-of-Fold predictions
    oof_preds = np.zeros((len(df), 2))
    
    for fold in range(CFG.n_folds):
        print(f"\n{'='*40}\nFold {fold+1}/{CFG.n_folds}\n{'='*40}")
        
        # Split Data
        trn_idx = folds[folds['fold'] != fold].index
        val_idx = folds[folds['fold'] == fold].index
        
        train_folds = df.loc[trn_idx].reset_index(drop=True)
        valid_folds = df.loc[val_idx].reset_index(drop=True)
        
        train_ds = DimABSADataset(train_folds, tokenizer, CFG.max_len)
        valid_ds = DimABSADataset(valid_folds, tokenizer, CFG.max_len)
        
        train_loader = DataLoader(train_ds, batch_size=CFG.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        valid_loader = DataLoader(valid_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        
        # Init Model
        model = DimABSAModel(CFG.model_name, pretrained=True)
        model.to(CFG.device)
        
        # Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
        num_train_steps = int(len(train_folds) / CFG.batch_size * CFG.epochs)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(num_train_steps*CFG.warmup_ratio), num_training_steps=num_train_steps)
        
        # Loss & FGM
        criterion = HybridLoss(alpha=0.3) # 70% CCC, 30% MSE
        fgm = FGM(model)
        
        best_score = float('inf')
        
        for epoch in range(CFG.epochs):
            model.train()
            scaler = torch.cuda.amp.GradScaler() # Mixed precision
            
            avg_loss = 0
            
            for step, inputs in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
                for k, v in inputs.items():
                    if k != 'labels':
                        inputs[k] = v.to(CFG.device)
                labels = inputs['labels'].to(CFG.device)
                
                with torch.cuda.amp.autocast():
                    v_out, a_out = model(inputs)
                    loss = criterion(v_out.squeeze(), labels[:, 0]) + criterion(a_out.squeeze(), labels[:, 1])
                    loss = loss / CFG.accum_iter
                
                scaler.scale(loss).backward()
                
                if (step + 1) % CFG.accum_iter == 0:
                    # Adversarial Attack
                    fgm.attack() 
                    with torch.cuda.amp.autocast():
                        v_out_adv, a_out_adv = model(inputs)
                        loss_adv = criterion(v_out_adv.squeeze(), labels[:, 0]) + criterion(a_out_adv.squeeze(), labels[:, 1])
                        loss_adv = loss_adv / CFG.accum_iter
                    scaler.scale(loss_adv).backward()
                    fgm.restore()
                    
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                
                avg_loss += loss.item() * CFG.accum_iter

            # Validation
            valid_preds = inference_fn(valid_loader, model, CFG.device)
            score = get_score(valid_folds[['Valence', 'Arousal']].values, valid_preds)
            print(f"Epoch {epoch+1} - loss: {avg_loss/len(train_loader):.4f} - val_rmse: {score:.4f}")
            
            if score < best_score:
                best_score = score
                print(f"✓ Found best model for Fold {fold+1}")
                torch.save(model.state_dict(), f"{output_dir}/model_fold{fold}_best.pth")
                oof_preds[val_idx] = valid_preds
        
        del model, optimizer, scheduler, scaler
        torch.cuda.empty_cache()
    
    # Calculate Overall CV Score
    overall_score = get_score(df[['Valence', 'Arousal']].values, oof_preds)
    print(f"\n{'='*20}\nCV Score: {overall_score:.5f}\n{'='*20}")
    return overall_score

# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def extract_id_num(s):
    m = re.search(r"(\d+)$", str(s))
    return int(m.group(1)) if m else -1

def run_prediction(lang, domain, data_dir, output_dir, model_path):
    print(f"Running Inference: {lang} - {domain}")
    
    # Load Test Data
    dev_file = f"{data_dir}/{lang}/{lang}_{domain}_dev_task1.jsonl" # Or test set
    if not os.path.exists(dev_file): 
        print(f"⚠️  Dev file not found: {dev_file}")
        return
    
    raw = load_jsonl(dev_file)
    df = process_data(raw)
    tokenizer = AutoTokenizer.from_pretrained(CFG.model_name)
    test_ds = DimABSADataset(df, tokenizer, CFG.max_len)
    test_loader = DataLoader(test_ds, batch_size=CFG.batch_size, shuffle=False, num_workers=2)
    
    # K-Fold Inference
    fold_preds = []
    for fold in range(CFG.n_folds):
        model = DimABSAModel(CFG.model_name, pretrained=False)
        path = f"{model_path}/model_fold{fold}_best.pth"
        if not os.path.exists(path):
            print(f"⚠️  Model not found: {path}")
            continue
        model.load_state_dict(torch.load(path, map_location=CFG.device))
        model.to(CFG.device)
        
        preds = inference_fn(test_loader, model, CFG.device)
        fold_preds.append(preds)
    
    if len(fold_preds) == 0:
        print("❌ No models found for inference")
        return
    
    # Average Predictions
    avg_preds = np.mean(fold_preds, axis=0)
    df['Valence'] = avg_preds[:, 0]
    df['Arousal'] = avg_preds[:, 1]
    
    # Format output
    df_sorted = df.sort_values(by="ID", key=lambda x: x.map(extract_id_num))
    grouped = df_sorted.groupby("ID", sort=False)
    
    os.makedirs(f"{output_dir}/predictions", exist_ok=True)
    os.makedirs(f"{output_dir}/subtask_1", exist_ok=True)
    output_file = f"{output_dir}/subtask_1/pred_{lang}_{domain}.jsonl"
    
    with open(output_file, "w", encoding="utf-8") as f:
        for gid, gdf in grouped:
            record = {"ID": gid, "Aspect_VA": []}
            for _, row in gdf.iterrows():
                # Clamp and round
                v = max(1.0, min(9.0, round(float(row['Valence']), 2)))
                a = max(1.0, min(9.0, round(float(row['Arousal']), 2)))
                record["Aspect_VA"].append({
                    "Aspect": row["Aspect"],
                    "VA": f"{v:.2f}#{a:.2f}"
                })
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    print(f"✅ Predictions saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, 
                       default='/home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/task-dataset/track_a/subtask_1')
    parser.add_argument('--work_dir', type=str, default='./working_sota')
    parser.add_argument('--output_dir', type=str, default='./subtask_1_sota')
    parser.add_argument('--lang', type=str, default=None)
    parser.add_argument('--domain', type=str, default=None)
    args = parser.parse_args()
    
    # Language-domain combinations
    combinations = [
        ('eng', 'restaurant'),
        ('eng', 'laptop'),
        ('zho', 'restaurant'),
        ('zho', 'laptop'),
        ('zho', 'finance'),
        ('jpn', 'hotel'),
        ('jpn', 'finance'),
        ('rus', 'restaurant'),
        ('tat', 'restaurant'),
        ('ukr', 'restaurant'),
    ]
    
    if args.lang and args.domain:
        combinations = [(args.lang, args.domain)]
    elif args.lang:
        combinations = [(l, d) for l, d in combinations if l == args.lang]
    elif args.domain:
        combinations = [(l, d) for l, d in combinations if d == args.domain]
    
    print(f"\n{'='*60}")
    print(f"SOTA Training - Track A Subtask 1")
    print(f"Model: {CFG.model_name}")
    print(f"Folds: {CFG.n_folds}")
    print(f"Total combinations: {len(combinations)}")
    print(f"{'='*60}\n")
    
    for lang, domain in combinations:
        print(f"\n{'='*60}")
        print(f"Training: {lang}_{domain}")
        print(f"{'='*60}")
        
        # Load Train Data
        train_file = f"{args.data_dir}/{lang}/{lang}_{domain}_train_alltasks.jsonl"
        if not os.path.exists(train_file):
            train_file = f"{args.data_dir}/{lang}/{lang}_{domain}_train_task1.jsonl"
            if not os.path.exists(train_file):
                print(f"⚠️  Train file not found for {lang}_{domain}")
                continue
        
        print(f"Training on {train_file}")
        raw_data = load_jsonl(train_file)
        df = process_data(raw_data)
        
        # Create Folds
        skf = KFold(n_splits=CFG.n_folds, shuffle=True, random_state=CFG.seed)
        folds = df.copy()
        folds['fold'] = -1
        for i, (trn_idx, val_idx) in enumerate(skf.split(df, df['Valence'])):
            folds.loc[val_idx, 'fold'] = i
        
        # Train
        model_save_path = os.path.join(args.work_dir, f"{lang}_{domain}")
        train_loop(folds, df, model_save_path)
        
        # Predict
        run_prediction(lang, domain, args.data_dir, args.output_dir, model_save_path)
    
    # Create submission zip
    print(f"\n{'='*60}")
    print("Creating submission zip...")
    zip_path = f"{args.output_dir}/subtask_1.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(f"{args.output_dir}/subtask_1"):
            for file in files:
                if file.endswith(".jsonl"):
                    full_path = os.path.join(root, file)
                    arcname = os.path.join("subtask_1", file)
                    zf.write(full_path, arcname)
    print(f"✅ Submission zip created: {zip_path}")
