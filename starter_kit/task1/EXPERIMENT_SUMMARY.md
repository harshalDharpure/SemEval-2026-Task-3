# Experiment Summary

## Overview

This document summarizes the 4 experiments to be completed according to the experiment table.

## Experiment Table

| # | Models | Size | Data | Description |
|---|--------|------|------|-------------|
| 1 | xlm-Roberta Fine-tuned in 80% train data for language XX | base | 20% | Direct fine-tuning without pretraining |
| 2 | VA-xlm-Roberta | base | 20% | Pretrained model, no fine-tuning (inference only) |
| 3 | VA-xlm-Roberta + Fine-tune in 80% train data for language XX | base | 20% | Pretraining + language-specific fine-tuning |
| 4 | Submission (best model from above) | base | TEST | Best model selection for final submission |

## Quick Start

### Run All Experiments

```bash
cd starter_kit/task1
source venv/bin/activate
bash run_experiments_gpu.sh
```

This will automatically:
1. Run pretraining (if needed)
2. Run all 3 experiments for each language
3. Evaluate on 20% test data
4. Select best models
5. Save all results to separate files

### Run Experiments Step by Step

```bash
# 1. Pretraining (for experiments 2 & 3)
python3 pretraining/pretrain.py \
    --data_dir data/train_80 \
    --output_dir pretraining/models \
    --languages eng rus ukr \
    --domains restaurant \
    --model_name xlm-roberta-base

# 2. Experiment 1: Direct fine-tuning
python3 run_all_experiments.py --experiments 1

# 3. Experiment 2: VA pretrained (inference only)
python3 run_all_experiments.py --experiments 2

# 4. Experiment 3: VA + Fine-tuning
python3 run_all_experiments.py --experiments 3

# 5. Collect results and select best
python3 run_all_experiments.py --experiments all --skip_pretraining
```

## Results Location

All results are saved in `experiments/` directory:

```
experiments/
├── exp1_direct_finetune/      # Experiment 1
│   ├── eng_restaurant/
│   │   ├── results/           # JSON, CSV, logs
│   │   └── subtask_1/         # Predictions
│   └── rus_restaurant/
├── exp2_va_pretrained/        # Experiment 2
│   └── ...
├── exp3_va_finetuned/          # Experiment 3
│   └── ...
├── submission/                 # Best models
│   ├── best_models.json
│   └── best_models_table.csv
└── experiment_results.csv     # Complete comparison table
```

## Result Files Format

Each experiment saves:
- **JSON**: Complete training results
- **CSV**: Per-epoch metrics (for analysis)
- **TXT**: Human-readable logs
- **Config**: Training configuration
- **Predictions**: JSONL format predictions

## Evaluation

All experiments are evaluated on **20% test data** using:
- **RMSE_VA**: Root Mean Squared Error for Valence-Arousal
- **PCC_V**: Pearson Correlation for Valence
- **PCC_A**: Pearson Correlation for Arousal

## Best Model Selection

After all experiments complete:
1. Results are collected into `experiment_results.csv`
2. Best model per language is selected (lowest RMSE_VA)
3. Saved to `experiments/submission/best_models.json`

## Current Status

[OK] **Code Ready**: All experiment scripts are implemented
[OK] **Result Saving**: Separate files with timestamps
[OK] **GPU Support**: Automatic GPU detection and usage
IN PROGRESS **Training**: Can be started with `bash run_experiments_gpu.sh`

## Next Steps

1. **Start Training**: Run `bash run_experiments_gpu.sh` in background
2. **Monitor**: Check logs and GPU usage
3. **Review Results**: After completion, review `experiment_results.csv`
4. **Select Best**: Best models automatically selected for submission
5. **Test Data**: Generate predictions on TEST data using best models
