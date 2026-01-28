# Model Improvements for VA Prediction

This directory contains improved models and training scripts to enhance arousal prediction and overall performance.

## Improvements Implemented

### 1. Arousal-Focused Architecture
- **Separate pathways** for Valence and Arousal prediction
- **Enhanced arousal pathway** with:
  - Multi-head self-attention to capture emotional intensity patterns
  - Convolutional features for intensity detection
  - Deeper architecture (2 FC layers vs 1 for valence)
- **Weighted loss function** with higher weight for arousal (default: 1.5x)

### 2. Support for Large Models
- **xlm-roberta-large** support with optimized hyperparameters
- Reduced batch size and increased gradient accumulation for memory efficiency
- Lower learning rate for stable training

### 3. Hyperparameter Tuning
- **Learning rates**: 1e-5, 2e-5, 3e-5
- **Batch sizes**: 2, 4, 8
- **Dropout rates**: 0.1, 0.15, 0.2
- **Arousal weights**: 1.2, 1.5, 2.0
- **Weight decay**: 0.01, 0.05, 0.1

### 4. Ensemble Methods
- **Weighted average** of multiple models
- Support for combining:
  - Improved base model
  - Improved large model
  - Original base model

## Directory Structure

```
improvement/
├── configs/
│   └── hyperparameters.json      # Hyperparameter configurations
├── scripts/
│   ├── improved_model.py         # Improved model architecture
│   ├── train_improved.py          # Training script
│   ├── ensemble_predictions.py   # Ensemble script
│   └── run_improvements.sh       # Batch training script
├── experiments/                   # Training outputs
├── models/                        # Saved models
└── predictions/                   # Generated predictions
```

## Usage

### 1. Train Improved Base Model

```bash
python3 improvement/scripts/train_improved.py \
    --config improvement/configs/hyperparameters.json \
    --data_dir ../task-dataset/track_a/subtask_1 \
    --output_dir improvement/experiments/improved_base_eng_restaurant \
    --lang eng \
    --domain restaurant \
    --pretrained_model pretraining/models/va_roberta_multilingual_best.pth
```

### 2. Train Improved Large Model

Modify the config to use large model settings, or use:

```bash
python3 improvement/scripts/train_improved.py \
    --config improvement/configs/hyperparameters.json \
    --data_dir ../task-dataset/track_a/subtask_1 \
    --output_dir improvement/experiments/improved_large_eng_restaurant \
    --lang eng \
    --domain restaurant \
    --pretrained_model pretraining/models/va_roberta_multilingual_best.pth
```

### 3. Generate Predictions

```bash
python3 generate_submission_predictions.py \
    --test_file /path/to/test.jsonl \
    --output_file improvement/predictions/pred_eng_restaurant.jsonl \
    --model_path improvement/experiments/improved_base_eng_restaurant/best_model.pth \
    --model_name xlm-roberta-base
```

### 4. Ensemble Predictions

```bash
python3 improvement/scripts/ensemble_predictions.py \
    --pred_files \
        improvement/predictions/pred_eng_restaurant_base.jsonl \
        improvement/predictions/pred_eng_restaurant_large.jsonl \
        submission_official/subtask_1/pred_eng_restaurant.jsonl \
    --weights 0.4 0.4 0.2 \
    --test_file /path/to/test.jsonl \
    --output_file improvement/predictions/pred_eng_restaurant_ensemble.jsonl
```

### 5. Batch Training

```bash
cd improvement
bash scripts/run_improvements.sh
```

## Model Architecture Details

### Improved Model Features

1. **Shared Feature Extraction**
   - Initial feature extraction shared between V and A
   - Layer normalization and dropout for regularization

2. **Valence Pathway** (Simpler)
   - Single FC layer (hidden_size → hidden_size/2)
   - Direct prediction head
   - Performs well already, so kept simple

3. **Arousal Pathway** (Complex)
   - Two FC layers for deeper representation
   - Multi-head self-attention (8 heads) to capture intensity patterns
   - Convolutional intensity features from sequence
   - Combines multiple feature sources

4. **Weighted Loss**
   - Valence loss: standard MSE
   - Arousal loss: MSE × arousal_weight (default 1.5)
   - Total: loss_v + loss_a × weight

## Hyperparameters

### Base Model
- Learning rate: 2e-5
- Batch size: 4
- Dropout: 0.1
- FC dropout: 0.2
- Arousal weight: 1.5
- Epochs: 10
- Early stopping patience: 5

### Large Model
- Learning rate: 1e-5
- Batch size: 2
- Dropout: 0.1
- FC dropout: 0.2
- Arousal weight: 1.5
- Epochs: 8
- Early stopping patience: 5
- Gradient accumulation: 4

## Expected Improvements

1. **Arousal Correlation**: Target PCC_A > 0.60 (from ~0.50)
2. **Overall RMSE**: Target < 1.4 (from ~1.5)
3. **Valence**: Maintain or improve PCC_V > 0.80

## Notes

- Training requires GPU with sufficient memory (especially for large model)
- Use mixed precision training (automatic with CUDA)
- Monitor validation RMSE for early stopping
- Ensemble typically improves performance by 2-5%
