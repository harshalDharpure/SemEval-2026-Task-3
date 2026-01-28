# Quick Start Guide - Model Improvements

## Overview

This improvement package implements:
1. ✅ Arousal-focused architecture with separate pathways
2. ✅ Support for xlm-roberta-large
3. ✅ Hyperparameter tuning configurations
4. ✅ Ensemble methods

## Quick Training Example

### 1. Train Improved Base Model (English)

```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1

python3 improvement/scripts/train_improved.py \
    --config improvement/configs/hyperparameters.json \
    --data_dir ../task-dataset/track_a/subtask_1 \
    --output_dir improvement/experiments/improved_base_eng_restaurant \
    --lang eng \
    --domain restaurant \
    --pretrained_model pretraining/models/va_roberta_multilingual_best.pth
```

### 2. Train Improved Large Model (English)

```bash
python3 improvement/scripts/train_improved.py \
    --config improvement/configs/hyperparameters.json \
    --data_dir ../task-dataset/track_a/subtask_1 \
    --output_dir improvement/experiments/improved_large_eng_restaurant \
    --lang eng \
    --domain restaurant \
    --pretrained_model pretraining/models/va_roberta_multilingual_best.pth
```

Note: The script will automatically detect "large" in the output directory name and use large model config.

### 3. Generate Predictions

```bash
# Base model predictions
python3 improvement/scripts/generate_improved_predictions.py \
    --test_file /DATA/vaneet_2221cs15/demo/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl \
    --output_file improvement/predictions/pred_eng_restaurant_base.jsonl \
    --model_path improvement/experiments/improved_base_eng_restaurant/best_model.pth \
    --model_name xlm-roberta-base

# Large model predictions
python3 improvement/scripts/generate_improved_predictions.py \
    --test_file /DATA/vaneet_2221cs15/demo/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl \
    --output_file improvement/predictions/pred_eng_restaurant_large.jsonl \
    --model_path improvement/experiments/improved_large_eng_restaurant/best_model.pth \
    --model_name xlm-roberta-large
```

### 4. Create Ensemble

```bash
python3 improvement/scripts/ensemble_predictions.py \
    --pred_files \
        improvement/predictions/pred_eng_restaurant_base.jsonl \
        improvement/predictions/pred_eng_restaurant_large.jsonl \
        submission_official/subtask_1/pred_eng_restaurant.jsonl \
    --weights 0.4 0.4 0.2 \
    --test_file /DATA/vaneet_2221cs15/demo/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl \
    --output_file improvement/predictions/pred_eng_restaurant_ensemble.jsonl
```

## Key Improvements

### Architecture Changes
- **Separate pathways**: Valence (simple) vs Arousal (complex)
- **Arousal features**:
  - Multi-head self-attention (8 heads)
  - Convolutional intensity features
  - Deeper FC layers (2 vs 1)
- **Weighted loss**: Arousal loss × 1.5 weight

### Hyperparameters
- **Base**: LR=2e-5, BS=4, epochs=10
- **Large**: LR=1e-5, BS=2, epochs=8, grad_accum=4

### Expected Results
- Arousal PCC: 0.50 → 0.60+ (target)
- Overall RMSE: 1.50 → 1.40- (target)
- Valence: Maintain >0.80 PCC

## File Structure

```
improvement/
├── configs/hyperparameters.json    # All hyperparameter configs
├── scripts/
│   ├── improved_model.py            # New architecture
│   ├── train_improved.py            # Training script
│   ├── generate_improved_predictions.py  # Prediction script
│   └── ensemble_predictions.py      # Ensemble script
├── experiments/                     # Training outputs
└── predictions/                     # Generated predictions
```

## Notes

- Training requires GPU (especially for large model)
- Monitor validation RMSE for best model selection
- Ensemble typically improves by 2-5%
- All scripts support both base and large models
