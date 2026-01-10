# Model Improvements for SemEval-2026 Task 3 Track A

## Overview
This document describes the improvements made to the baseline model for Dimensional Aspect-Based Sentiment Analysis (DimABSA), specifically focusing on improving Valence-Arousal (VA) prediction accuracy.

## Key Improvements

### 1. Hierarchical VA Prediction Architecture
**Problem**: The original model predicted Valence and Arousal independently, ignoring their interdependency.

**Solution**: Implemented a hierarchical prediction approach:
- **Step 1**: Predict Arousal (A Score) first using a fully connected layer
- **Step 2**: Predict Valence (V Score) using both:
  - Original embeddings (skip connection)
  - Predicted Arousal score

This architecture is inspired by the dimensional model of emotion, where arousal and valence are related dimensions.

### 2. Skip Connections
Added skip connections from the BERT embeddings directly to the Valence prediction layer, allowing the model to:
- Preserve original semantic information
- Combine it with arousal information
- Improve gradient flow during training

### 3. Combined VA Loss Function
**New Loss Component**: `calculate_va_combined_loss()`
- Calculates Euclidean distance in VA space between predicted and gold values
- Normalizes by maximum possible distance (8√2 ≈ 11.31)
- Accounts for the interdependency between V and A

**Loss Formula**:
```
VA_Combined_Loss = MSE(normalized_VA_distance)
where normalized_VA_distance = sqrt((V_pred - V_gold)² + (A_pred - A_gold)²) / (8√2)
```

### 4. Output Clamping
- All VA predictions are clamped to the valid range [1.0, 9.0]
- Ensures outputs meet competition requirements
- Applied during both training and inference

### 5. Improved Loss Weighting
Updated loss weights for better balance:
- Valence loss: 0.15
- Arousal loss: 0.15
- VA Combined loss: 0.1
- Category loss: 1.0 (unchanged)
- Aspect/Opinion losses: 1.0 each (unchanged)

## Model Architecture

```
BERT Embeddings
    │
    ├─→ Fully Connected Layer #1 → Arousal Score (A)
    │
    └─→ [Skip Connection] ──┐
                            │
                            ↓
                    Fully Connected Layer #2 → Valence Score (V)
                            ↑
                            │
                    Arousal Score (A) ────┘
```

## Training Improvements

### Hyperparameters
- **Epochs**: 5 (increased from 3)
- **Batch Size**: 8
- **BERT Learning Rate**: 2e-5 (increased from 1e-5)
- **Other Parameters LR**: 1e-3
- **Warm-up**: 10% of training steps
- **Inference Beta**: 0.85 (tuned for better precision-recall balance)

### Training Process
1. Predict Arousal first
2. Cache Arousal score
3. Predict Valence using embeddings + Arousal
4. Calculate individual and combined losses
5. Backpropagate through hierarchical structure

## Expected Benefits

1. **Better VA Accuracy**: Hierarchical prediction captures interdependency
2. **Improved cF1 Score**: Better VA predictions lead to higher continuous F1
3. **Lower RMSE**: More accurate VA scores reduce RMSE for Subtask 1
4. **Robust Predictions**: Clamping ensures all outputs are valid

## Usage

### Training
```bash
# Train a single model
python run_task2&3_trainer_multilingual.py \
    --task 3 \
    --domain res \
    --language eng \
    --train_data eng_restaurant_train_alltasks.jsonl \
    --infer_data eng_restaurant_dev_task3.jsonl \
    --bert_model_type bert-base-multilingual-uncased \
    --mode train \
    --epoch_num 5 \
    --batch_size 8 \
    --tuning_bert_rate 2e-5

# Or use the batch training script
bash train_all_track_a.sh
```

### Inference
```bash
python run_task2&3_trainer_multilingual.py \
    --task 3 \
    --domain res \
    --language eng \
    --train_data eng_restaurant_train_alltasks.jsonl \
    --infer_data eng_restaurant_dev_task3.jsonl \
    --bert_model_type bert-base-multilingual-uncased \
    --mode inference
```

## Files Modified

1. `DimABSAModel.py`: Added hierarchical VA prediction architecture
2. `run_task2&3_trainer_multilingual.py`: Updated training and inference to use hierarchical prediction
3. `Utils.py`: Added combined VA loss function and output clamping

## References

- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6), 1161-1178.
- The competition evaluation metric uses continuous F1 (cF1) which accounts for VA prediction accuracy.
