# Results File Structure

This document describes how all experiment results are stored in separate files.

## Directory Structure

```
experiments/
├── exp1_direct_finetune/          # Experiment 1: Direct fine-tuning
│   ├── eng_restaurant/
│   │   ├── results/
│   │   │   ├── finetune_eng_restaurant_config_YYYYMMDD_HHMMSS.json
│   │   │   ├── finetune_eng_restaurant_results_YYYYMMDD_HHMMSS.json
│   │   │   ├── finetune_eng_restaurant_metrics_YYYYMMDD_HHMMSS.csv
│   │   │   └── finetune_eng_restaurant_log_YYYYMMDD_HHMMSS.txt
│   │   └── subtask_1/
│   │       └── pred_eng_restaurant.jsonl
│   ├── rus_restaurant/
│   │   └── ...
│   └── ukr_restaurant/
│       └── ...
│
├── exp2_va_pretrained/              # Experiment 2: VA pretrained (inference only)
│   └── [same structure as exp1]
│
├── exp3_va_finetuned/              # Experiment 3: VA + Fine-tuning
│   └── [same structure as exp1]
│
├── submission/                      # Best model selection
│   ├── best_models.json            # Best models per language
│   └── best_models_table.csv       # Summary table
│
└── experiment_results.csv          # Complete comparison table
```

## File Types and Contents

### 1. Config JSON (`*_config_*.json`)
Contains training configuration:
```json
{
  "model_name": "va_roberta_eng_restaurant",
  "pretrained_model": "NONE" or "path/to/pretrained",
  "language": "eng",
  "domain": "restaurant",
  "epochs": 5,
  "batch_size": 4,
  "learning_rate": 1.5e-05,
  "max_len": 192,
  "dropout": 0.1,
  "fc_dropout": 0.3,
  "early_stopping_patience": 3,
  "train_samples": 1991,
  "val_samples": 222,
  "test_samples": 566,
  "start_time": "2026-01-14 00:14:59"
}
```

### 2. Results JSON (`*_results_*.json`)
Contains complete training results:
```json
{
  "config": { ... },
  "epochs_data": [
    {
      "epoch": 1,
      "train_loss": 0.5234,
      "val_loss": 0.4567,
      "val_rmse": 0.3456,
      "is_best": true,
      "timestamp": "2026-01-14 00:15:23",
      "epoch_time_seconds": 45.67
    },
    ...
  ],
  "best_rmse": 0.3456,
  "best_epoch": 1,
  "total_epochs_trained": 3,
  "early_stopped": true,
  "training_completed": "2026-01-14 00:16:45",
  "last_updated": "2026-01-14 00:16:45"
}
```

### 3. Metrics CSV (`*_metrics_*.csv`)
Per-epoch metrics for analysis:
```csv
Epoch,Train_Loss,Val_Loss,Val_RMSE,Is_Best,Early_Stopped,Timestamp
1,0.5234,0.4567,0.3456,Yes,No,2026-01-14 00:15:23
2,0.4892,0.4321,0.3234,Yes,No,2026-01-14 00:16:08
3,0.4567,0.4456,0.3456,No,Yes,2026-01-14 00:16:45
```

### 4. Training Log (`*_log_*.txt`)
Human-readable training log:
```
Fine-tuning Log - Started: 2026-01-14 00:14:59
============================================================
Language: eng, Domain: restaurant
Pretrained model: NONE
Train samples: 1991, Val samples: 222
============================================================

Epoch 1/5 - 2026-01-14 00:15:23
  Train Loss: 0.5234
  Val Loss: 0.4567
  Val RMSE: 0.3456
  Time: 45.67s
  [OK] Best model saved (RMSE: 0.3456)
...
```

### 5. Predictions (`pred_*.jsonl`)
Test predictions in JSONL format:
```jsonl
{"Text": "...", "Aspect_VA": [{"Aspect": "...", "VA": "5.2#4.8"}]}
{"Text": "...", "Aspect_VA": [{"Aspect": "...", "VA": "6.1#5.3"}]}
...
```

### 6. Best Models (`submission/best_models.json`)
Selected best models per language:
```json
[
  {
    "experiment": "exp3",
    "model": "VA-xlm-Roberta + Fine-tune in 80% train data",
    "language": "eng",
    "domain": "restaurant",
    "eval_rmse_va": 0.3234,
    "eval_pcc_v": 0.8567,
    "eval_pcc_a": 0.8234,
    "output_dir": "experiments/exp3_va_finetuned/eng_restaurant"
  },
  ...
]
```

### 7. Results Table (`experiment_results.csv`)
Complete comparison of all experiments:
```csv
experiment,model,size,language,domain,data,best_rmse,eval_rmse_va,eval_pcc_v,eval_pcc_a,best_epoch,output_dir
exp1,xlm-Roberta Fine-tuned in 80% train data,base,eng,restaurant,20%,0.3456,0.3456,0.8234,0.7890,1,experiments/exp1_direct_finetune/eng_restaurant
exp2,VA-xlm-Roberta,base,eng,restaurant,20%,N/A,0.4123,0.7567,0.7234,0,experiments/exp2_va_pretrained/eng_restaurant
exp3,VA-xlm-Roberta + Fine-tune in 80% train data,base,eng,restaurant,20%,0.3234,0.3234,0.8567,0.8234,2,experiments/exp3_va_finetuned/eng_restaurant
...
```

## File Naming Convention

All files use timestamp format: `YYYYMMDD_HHMMSS`

Example:
- `finetune_eng_restaurant_results_20260114_001459.json`
- `finetune_eng_restaurant_metrics_20260114_001459.csv`
- `finetune_eng_restaurant_log_20260114_001459.txt`
- `finetune_eng_restaurant_config_20260114_001459.json`

This ensures:
- [OK] No file overwrites
- [OK] Easy to track experiment runs
- [OK] Can compare multiple runs
- [OK] Chronological ordering

## Accessing Results

### View Latest Results
```bash
# Find latest results JSON
find experiments -name "*_results_*.json" -type f -printf '%T@ %p\n' | sort -n | tail -1

# View results
cat experiments/exp1_direct_finetune/eng_restaurant/results/*_results_*.json | python3 -m json.tool
```

### Compare Experiments
```bash
# View comparison table
cat experiments/experiment_results.csv | column -t -s','
```

### Check Best Models
```bash
# View best models
cat experiments/submission/best_models.json | python3 -m json.tool
```

## Notes

- All files are saved **during training** (not just at the end)
- JSON files are updated after each epoch
- CSV files are appended after each epoch
- Log files are written in real-time
- Predictions are saved after training completes
- Results table is created after all experiments complete
