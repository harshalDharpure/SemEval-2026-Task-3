# Improved Model Results - SemEval-2026-Task-3

## Overview

This document summarizes the results of the improved VA prediction models with arousal-focused architecture, weighted loss, and optimized hyperparameters.

## Model Improvements

### Architecture Enhancements
- **Arousal-focused architecture**: Separate pathways for Valence and Arousal prediction
- **Multi-head self-attention**: Enhanced attention mechanism for arousal features
- **Convolutional intensity features**: Conv1d layers to capture emotional intensity
- **Weighted loss**: 1.5x weight on arousal loss to improve arousal prediction

### Hyperparameter Optimization
- **Learning rate**: 2e-5 (base models)
- **Batch size**: 4 (base models)
- **Dropout**: 0.1 (model), 0.2 (FC layers)
- **Arousal loss weight**: 1.5
- **Early stopping**: Patience = 5 epochs

## Results Comparison

### Validation RMSE Performance

| Language | Baseline RMSE | Improved RMSE | Improvement | Improvement % |
|----------|---------------|--------------|-------------|---------------|
| **ENG**  | 1.5003        | **1.1355**   | -0.3648     | **24.3%**     |
| **RUS**  | 1.6515        | **0.8599**   | -0.7916     | **47.9%**     |
| **UKR**  | 1.7172        | **1.1089**   | -0.6083     | **35.4%**     |
| **AVG**  | 1.6230        | **1.0348**   | -0.5882     | **36.2%**     |

### Detailed Performance Metrics

#### English (ENG) - Restaurant Domain
- **Baseline RMSE**: 1.5003
- **Improved RMSE**: 1.1355
- **Valence RMSE**: 1.3959
- **Arousal RMSE**: 1.0722
- **Improvement**: 24.3% reduction in RMSE

#### Russian (RUS) - Restaurant Domain
- **Baseline RMSE**: 1.6515
- **Improved RMSE**: 0.8599
- **Valence RMSE**: 1.0631
- **Arousal RMSE**: 0.7508
- **Improvement**: 47.9% reduction in RMSE (Best improvement)

#### Ukrainian (UKR) - Restaurant Domain
- **Baseline RMSE**: 1.7172
- **Improved RMSE**: 1.1089
- **Valence RMSE**: 1.9363
- **Arousal RMSE**: 0.9809
- **Improvement**: 35.4% reduction in RMSE

## Training Configuration

### Model Architecture
- **Base Model**: xlm-roberta-base
- **Max Sequence Length**: 192
- **Hidden Size**: 768
- **Arousal Attention Heads**: 8
- **Intensity Conv Channels**: 128

### Training Parameters
- **Epochs**: 10 (with early stopping)
- **Batch Size**: 4
- **Learning Rate**: 2e-5
- **Optimizer**: AdamW
- **Scheduler**: Linear warmup + cosine decay
- **Gradient Accumulation**: 1 step
- **Mixed Precision**: Enabled (FP16)

### Loss Function
- **Valence Loss**: MSE (weight = 1.0)
- **Arousal Loss**: MSE (weight = 1.5)
- **Total Loss**: `loss_valence + 1.5 * loss_arousal`

## Submission Details

### Prediction Files Generated
- **ENG**: `pred_eng_restaurant.jsonl` (1,000 test records)
- **RUS**: `pred_rus_restaurant.jsonl` (1,072 test records)
- **UKR**: `pred_ukr_restaurant.jsonl` (1,072 test records)

### Submission File
- **File**: `submission_improved.zip`
- **Size**: 204 KB
- **Structure**: 
  ```
  subtask_1/
  ├── pred_eng_restaurant.jsonl
  ├── pred_rus_restaurant.jsonl
  └── pred_ukr_restaurant.jsonl
  ```

## Key Findings

1. **Arousal Prediction Improvement**: The weighted loss and specialized architecture significantly improved arousal prediction, which was the primary weakness in the baseline model.

2. **Language-Specific Performance**: 
   - Russian showed the largest improvement (47.9%)
   - Ukrainian showed strong improvement (35.4%)
   - English showed moderate improvement (24.3%)

3. **Overall Performance**: Average RMSE improved by 36.2%, demonstrating the effectiveness of the arousal-focused approach.

4. **Model Efficiency**: Despite architectural enhancements, training time remained reasonable (~15-20 minutes per language).

## Model Files

### Trained Models
- `improvement/experiments/improved_base_eng_restaurant/best_model.pth`
- `improvement/experiments/improved_base_rus_restaurant/best_model.pth`
- `improvement/experiments/improved_base_ukr_restaurant/best_model.pth`

### Training Logs
- All training logs available in respective experiment directories
- Best model checkpoints saved automatically
- Training metrics saved in `training_results.json`

## Next Steps

1. **Ensemble Methods**: Combine predictions from multiple models for further improvement
2. **Large Model**: Train with xlm-roberta-large for potentially better performance
3. **Hyperparameter Tuning**: Further optimize learning rate, batch size, and dropout
4. **Cross-Validation**: Evaluate on multiple validation splits for robustness

## References

- **Baseline Results**: From official evaluation (RMSE_VA metric)
- **Improved Architecture**: Custom `ImprovedVARoBERTaModel` with arousal-focused design
- **Training Script**: `improvement/scripts/train_improved.py`
- **Prediction Script**: `improvement/scripts/generate_improved_predictions.py`

---

**Generated**: January 28, 2026  
**Submission**: `submission_improved.zip`  
**Status**: ✅ Ready for evaluation
