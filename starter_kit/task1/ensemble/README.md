# Ensemble Methods for DimABSA Task 1

This folder contains ensemble methods to combine predictions from multiple models to improve performance.

## 📁 Structure

```
ensemble/
├── ensemble_combiner.py      # Core ensemble combination script
├── run_ensemble_experiments.py  # Automated experiment runner
├── results/                   # Ensemble predictions and results
├── logs/                      # Experiment logs
└── configs/                   # Ensemble configurations
```

## 🎯 Ensemble Strategies

1. **Equal Weight Average**: Simple average of all model predictions
2. **Weighted Average**: Weighted average (default: Exp3=0.7, Exp1=0.3)
3. **Median**: Median of all predictions (robust to outliers)
4. **Best Model**: Select prediction from best performing model

## 🚀 Quick Start

### Run All Ensemble Experiments

```bash
cd ensemble
python3 run_ensemble_experiments.py --ensembles exp1_exp3 --strategies all --languages eng rus ukr
```

### Manual Ensemble Combination

```bash
python3 ensemble_combiner.py \
    --pred_files ../experiments/exp1_direct_finetune/eng_restaurant/results/predictions_*.jsonl \
                 ../experiments/exp3_va_finetuned/eng_restaurant/results/predictions_*.jsonl \
    --output_file results/ensemble_eng.jsonl \
    --strategy weighted_avg \
    --weights 0.3 0.7
```

## 📊 Ensemble Combinations

- **exp1_exp3**: Combine Experiment 1 (direct fine-tuning) + Experiment 3 (VA pretrained + fine-tuning)
- **base_large**: Combine base model + large model predictions
- **all_models**: Combine all available models

## 📈 Expected Improvements

- **5-10% RMSE reduction** compared to single best model
- **More robust predictions** through model diversity
- **Better generalization** across different languages

## 📝 Output Files

- `results/{ensemble}_{strategy}/{lang}/ensemble_{lang}_{domain}_{timestamp}.jsonl` - Ensemble predictions
- `results/{ensemble}_{strategy}/{lang}/ensemble_{lang}_{domain}_{timestamp}_metrics.json` - Evaluation metrics
- `results/{ensemble}_{strategy}/{lang}/ensemble_{lang}_{domain}_{timestamp}_config.json` - Ensemble configuration
- `results/ensemble_results_summary.csv` - Summary of all experiments

## 🔍 Evaluation

Ensemble predictions are automatically evaluated using the official evaluation script:
- RMSE_VA: Root Mean Square Error for Valence-Arousal
- PCC_V: Pearson Correlation Coefficient for Valence
- PCC_A: Pearson Correlation Coefficient for Arousal
