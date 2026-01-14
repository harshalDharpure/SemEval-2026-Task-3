# Training Results Format

This document describes the separate result files that are saved during model training.

## Result Files Structure

All results are saved in timestamped separate files for easy tracking and analysis.

### Pretraining Results (`pretraining/models/results/`)

For each pretraining run, the following files are created with timestamps:

1. **`pretraining_results_YYYYMMDD_HHMMSS.json`**
   - Complete training results in JSON format
   - Contains: config, all epoch data, best RMSE, training times
   - Structure:
     ```json
     {
       "config": {...},
       "epochs_data": [
         {
           "epoch": 1,
           "train_loss": 0.1234,
           "val_loss": 0.1456,
           "val_rmse": 0.7890,
           "is_best": false,
           "timestamp": "2026-01-12 10:30:00",
           "epoch_time_seconds": 120.5
         }
       ],
       "best_rmse": 0.7890,
       "best_epoch": 3,
       "training_completed": "2026-01-12 11:00:00"
     }
     ```

2. **`pretraining_metrics_YYYYMMDD_HHMMSS.csv`**
   - Per-epoch metrics in CSV format for easy analysis
   - Columns: Epoch, Train_Loss, Val_Loss, Val_RMSE, Is_Best, Timestamp
   - Can be opened in Excel or pandas for plotting

3. **`pretraining_log_YYYYMMDD_HHMMSS.txt`**
   - Human-readable training log
   - Contains: start time, configuration, per-epoch details, completion summary
   - Useful for quick review of training progress

4. **`training_config_YYYYMMDD_HHMMSS.json`**
   - Training configuration snapshot
   - Contains: model name, hyperparameters, data info, start time
   - Useful for reproducing experiments

### Fine-tuning Results (`finetuning/models/results/`)

For each fine-tuning run (per language-domain combination), separate files are created:

1. **`finetune_{lang}_{domain}_results_YYYYMMDD_HHMMSS.json`**
   - Complete fine-tuning results
   - Similar structure to pretraining results
   - Includes early stopping information

2. **`finetune_{lang}_{domain}_metrics_YYYYMMDD_HHMMSS.csv`**
   - Per-epoch metrics with early stopping flag
   - Columns: Epoch, Train_Loss, Val_Loss, Val_RMSE, Is_Best, Early_Stopped, Timestamp

3. **`finetune_{lang}_{domain}_log_YYYYMMDD_HHMMSS.txt`**
   - Training log with early stopping details
   - Shows patience counter and early stopping triggers

4. **`finetune_{lang}_{domain}_config_YYYYMMDD_HHMMSS.json`**
   - Fine-tuning configuration
   - Includes pretrained model path, domain, language info

5. **`predictions_{lang}_{domain}_YYYYMMDD_HHMMSS.jsonl`**
   - Timestamped copy of predictions
   - Same format as submission files
   - Useful for tracking prediction history

## Example File Names

```
pretraining/models/results/
├── pretraining_results_20260112_103000.json
├── pretraining_metrics_20260112_103000.csv
├── pretraining_log_20260112_103000.txt
└── training_config_20260112_103000.json

finetuning/models/results/
├── finetune_eng_restaurant_results_20260112_110000.json
├── finetune_eng_restaurant_metrics_20260112_110000.csv
├── finetune_eng_restaurant_log_20260112_110000.txt
├── finetune_eng_restaurant_config_20260112_110000.json
├── predictions_eng_restaurant_20260112_110000.jsonl
├── finetune_eng_laptop_results_20260112_120000.json
├── finetune_eng_laptop_metrics_20260112_120000.csv
├── finetune_eng_laptop_log_20260112_120000.txt
├── finetune_eng_laptop_config_20260112_120000.json
└── predictions_eng_laptop_20260112_120000.jsonl
```

## Benefits of Separate Files

1. **Easy Analysis**: CSV files can be directly imported into analysis tools
2. **Version Control**: Timestamped files allow tracking of multiple training runs
3. **Quick Review**: Log files provide human-readable summaries
4. **Reproducibility**: Config files capture exact training parameters
5. **History Tracking**: Multiple runs can be compared side-by-side

## Usage

### View Training Progress
```bash
# View latest log
tail -f finetuning/models/results/finetune_eng_restaurant_log_*.txt

# View metrics in CSV
cat finetuning/models/results/finetune_eng_restaurant_metrics_*.csv
```

### Analyze Results
```python
import pandas as pd
import json

# Load metrics
df = pd.read_csv('finetuning/models/results/finetune_eng_restaurant_metrics_*.csv')
print(df.describe())

# Plot training curves
import matplotlib.pyplot as plt
plt.plot(df['Epoch'], df['Train_Loss'], label='Train Loss')
plt.plot(df['Epoch'], df['Val_Loss'], label='Val Loss')
plt.legend()
plt.show()

# Load full results
with open('finetuning/models/results/finetune_eng_restaurant_results_*.json') as f:
    results = json.load(f)
    print(f"Best RMSE: {results['best_rmse']}")
    print(f"Best Epoch: {results['best_epoch']}")
```

## Running Training

To train the model and generate all result files:

```bash
cd starter_kit/task1
bash train_model.sh
```

Or run steps individually:

```bash
# Step 1: Pretraining
python3 pretraining/pretrain.py \
    --data_dir data/train_80 \
    --output_dir pretraining/models \
    --languages eng rus ukr \
    --domains restaurant \
    --model_name xlm-roberta-base

# Step 2: Fine-tuning
python3 finetuning/finetune.py \
    --pretrained_model_dir pretraining/models \
    --data_dir data/train_80 \
    --test_data_dir data/test_20 \
    --output_dir finetuning/models \
    --lang eng \
    --domains restaurant laptop \
    --model_name xlm-roberta-base
```
