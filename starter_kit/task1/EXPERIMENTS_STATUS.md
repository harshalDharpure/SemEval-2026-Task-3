# Experiments Status Report

## [OK] Completed Fixes

1. **Fixed Model Loading**: Updated `finetune.py` to properly load `.pth` pretrained models
2. **Fixed Prediction Format**: Updated prediction saving to handle `Quadruplet` format from test data
3. **Regenerated Predictions**: All Experiment 1 predictions have been regenerated with correct format

##  Current Status

### Experiment 1: Direct Fine-tuning [OK]
- **Status**: COMPLETED for all 3 languages (eng, rus, ukr)
- **Results**: Training completed, predictions generated
- **Best RMSE (Validation)**:
  - English: 1.24 (epoch 3)
  - Russian: 0.89 (epoch 4)  
  - Ukrainian: 1.03 (epoch 4)
- **Predictions**: [OK] Regenerated with correct format
- **Test Evaluation**: [WARN] Evaluation script has issues with empty Aspect_VA arrays

### Experiment 2: VA-xlm-Roberta Pretrained [OK]
- **Status**: COMPLETED for all 3 languages
- **Results**: Inference completed, predictions generated
- **Predictions**: [OK] Generated with correct format
- **Test Evaluation**: [WARN] Same evaluation script issue

### Experiment 3: VA-xlm-Roberta + Fine-tuning [WARN]
- **Status**: PARTIALLY COMPLETED
- **Issue**: GPU out of memory error during training
- **Solution Needed**: 
  - Wait for GPU memory to free up, OR
  - Reduce batch size, OR
  - Run experiments sequentially instead of in parallel

##  Results Files

All results are saved in separate JSON files:
- Location: `experiments/exp*/{lang}_restaurant/results/`
- Files include:
  - `*_results_*.json` - Complete training metrics
  - `*_metrics_*.csv` - Epoch-wise metrics
  - `*_log_*.txt` - Training logs
  - `predictions_*.jsonl` - Test predictions

## [WARN] Known Issues

1. **Evaluation Script**: The official evaluation script fails when some records have empty `Aspect_VA` arrays (e.g., records with "NULL" aspects). This is expected behavior but the script needs to handle it more gracefully.

2. **GPU Memory**: Experiment 3 requires more GPU memory. Other processes are using the GPU, causing OOM errors.

##  Next Steps

1. **Wait for GPU**: Let other processes finish, then retry Experiment 3
2. **Manual Evaluation**: For now, use validation RMSE from training results
3. **Alternative**: Run Experiment 3 with reduced batch size

##  Training Metrics Available

Even though test evaluation shows "N/A", you have:
- **Validation RMSE** from training (best_rmse in JSON files)
- **Complete training history** (epoch-by-epoch in JSON/CSV)
- **Predictions files** ready for manual evaluation

##  Files to Check

- **Results Table**: `experiments/experiment_results.csv`
- **Individual Results**: `experiments/exp*/{lang}_restaurant/results/*_results_*.json`
- **Predictions**: `experiments/exp*/{lang}_restaurant/results/predictions_*.jsonl`

---

**Last Updated**: $(date)
**Status**: Experiments 1 & 2 complete, Experiment 3 pending GPU memory
