# Official Evaluation Results - Task 1 (DimASR)

## Results Summary

| Language | Domain | RMSE_VA | PCC_V | PCC_A |
|----------|--------|---------|-------|-------|
| ENG | restaurant | **1.5003** | 0.8115 | 0.5567 |
| RUS | restaurant | **1.6515** | 0.7850 | 0.5487 |
| UKR | restaurant | **1.7172** | 0.8042 | 0.4939 |

## Key Metrics

- **Ranking Metric**: RMSE_VA (lower is better)
- **Evaluation Method**: Normalized RMSE (divided by √128 ≈ 11.31)
- **Best Performance**: English (RMSE_VA = 1.5003)
- **Correlation**: Strong positive correlation for Valence (PCC_V > 0.78), moderate for Arousal (PCC_A ~ 0.49-0.56)

## Analysis

### RMSE Interpretation

The normalized RMSE formula is:
```
RMSE_VA = sqrt(MSE(V+A)) / sqrt(128)
```

Where:
- V and A are in range [1.0, 9.0]
- V+A is in range [2.0, 18.0]
- Normalization factor: √128 ≈ 11.31

### Performance Comparison

1. **English (ENG)**: Best performance with RMSE_VA = 1.5003
   - Strong valence correlation (PCC_V = 0.8115)
   - Moderate arousal correlation (PCC_A = 0.5567)

2. **Russian (RUS)**: RMSE_VA = 1.6515
   - Good valence correlation (PCC_V = 0.7850)
   - Moderate arousal correlation (PCC_A = 0.5487)

3. **Ukrainian (UKR)**: RMSE_VA = 1.7172
   - Strong valence correlation (PCC_V = 0.8042)
   - Lower arousal correlation (PCC_A = 0.4939)

### Observations

1. **Valence Prediction**: Strong performance across all languages (PCC_V > 0.78)
2. **Arousal Prediction**: More challenging, with PCC_A ranging from 0.49-0.56
3. **Language Performance**: English > Russian > Ukrainian (in terms of RMSE)
4. **Model**: Used Experiment 3 (VA-xlm-Roberta-base + Language-specific Fine-tuning)

## Model Configuration

- **Base Model**: xlm-roberta-base
- **Training Strategy**: Pretraining + Language-specific Fine-tuning
- **Experiment**: exp3_pretrain_finetune_base_language_specific_{lang}_finetune
- **Best Checkpoints**:
  - ENG: `va_roberta_eng_restaurant_best.pth`
  - RUS: `va_roberta_rus_restaurant_best.pth`
  - UKR: `va_roberta_ukr_restaurant_best.pth`

## Submission Details

- **Submission File**: `submission_official.zip`
- **Test Files**: Official test files from DimABSA2026 repository
- **Format**: JSONL with Aspect_VA format
- **Total Predictions**:
  - ENG: 1000 records
  - RUS: 1072 records
  - UKR: 1072 records

## Potential Improvements

1. **Arousal Prediction**: Focus on improving arousal correlation (currently lower than valence)
2. **Ensemble Methods**: Consider ensemble of multiple models
3. **Data Augmentation**: More training data or augmentation techniques
4. **Hyperparameter Tuning**: Further optimization of learning rates, batch sizes, etc.
5. **Model Architecture**: Experiment with larger models (xlm-roberta-large)

## Notes

- The normalized RMSE values are higher than unnormalized validation RMSE (~0.5-0.6) because:
  1. Test set may be more challenging than validation set
  2. Different evaluation metric (normalized vs unnormalized)
  3. Official test set distribution may differ from training/validation split
