# Heatmap Visualization Script

## Overview

The `visualization_heatmap.py` script generates heatmap visualizations showing prediction errors (MSE/RMSE) for different aspect categories across Valence and Arousal dimensions.

## Features

- ✅ Single model visualization
- ✅ Multi-model comparison
- ✅ Supports both MSE and RMSE metrics
- ✅ Automatic CSV export for data analysis
- ✅ High-resolution PNG output (300 DPI)
- ✅ Handles missing predictions gracefully
- ✅ Filters categories by minimum sample count

## Installation

```bash
pip install matplotlib seaborn pandas numpy
```

**Note**: If matplotlib is not available, the script will still generate CSV files with the error data.

## Usage

### Single Model Visualization

```bash
python visualization/visualization_heatmap.py \
    -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
    -p experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl \
    -o visualization/heatmaps_png \
    -n "VA-xlm-Roberta-base + Fine-tune" \
    -m both
```

### Compare Multiple Models

```bash
python visualization/visualization_heatmap.py \
    -g data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl \
    -p experiments/exp1_direct_finetune_base_language_specific_eng/subtask_1/_converted/pred_eng_restaurant.jsonl \
      experiments/exp2_pretrained_only_base_language_specific_eng/subtask_1/_converted/pred_eng_restaurant.jsonl \
      experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl \
    -n "Exp1: Direct Fine-tune" "Exp2: Pretrained Only" "Exp3: Pretrained + Fine-tune" \
    -o visualization/heatmaps_png \
    -m both
```

### Command Line Arguments

- `-g, --gold`: **Required**. Path to gold standard JSONL file
- `-p, --pred`: **Required**. Path(s) to prediction JSONL file(s) (can specify multiple)
- `-n, --names`: Model names for comparison (same order as --pred files)
- `-o, --output_dir`: Output directory (default: `./visualization/heatmaps_png`)
- `-m, --metric`: Metric to visualize - `MSE`, `RMSE`, or `both` (default: `both`)
- `--min_samples`: Minimum number of samples per category (default: 3)
- `--show`: Show plots in addition to saving them (requires display)

## Output Files

For each model, the script generates:

1. **CSV file**: `{model_name}_category_errors.csv`
   - Contains: Category, Valence_MSE, Arousal_MSE, Valence_RMSE, Arousal_RMSE, Sample_Count

2. **Heatmap images** (if matplotlib available):
   - `{model_name}_MSE_heatmap.png` (if `-m MSE` or `-m both`)
   - `{model_name}_RMSE_heatmap.png` (if `-m RMSE` or `-m both`)

3. **Comparison heatmaps** (if multiple models):
   - `comparison_MSE_heatmap.png`
   - `comparison_RMSE_heatmap.png`

## Example Output

### CSV File Structure

| Category | Valence_MSE | Arousal_MSE | Valence_RMSE | Arousal_RMSE | Sample_Count |
|----------|-------------|-------------|--------------|--------------|--------------|
| NULL | 2.978 | 1.606 | 1.726 | 1.268 | 172 |
| food | 2.790 | 1.384 | 1.670 | 1.176 | 55 |
| service | 3.748 | 0.911 | 1.936 | 0.954 | 51 |
| decor | 0.771 | 0.427 | 0.878 | 0.653 | 9 |

### Heatmap Visualization

- **Rows**: Aspect categories (sorted by frequency)
- **Columns**: Valence and Arousal dimensions
- **Colors**: Yellow-Orange-Red colormap (higher = worse performance)
- **Annotations**: Exact error values in each cell

## Integration with Your Experiments

### Quick Script for All Experiments

```bash
#!/bin/bash
# Generate heatmaps for all experiments

LANG="eng"
DOMAIN="restaurant"
GOLD="data/test_20/${LANG}/${LANG}_${DOMAIN}_train_alltasks_test_20.jsonl"

python visualization/visualization_heatmap.py \
    -g "$GOLD" \
    -p experiments/exp1_direct_finetune_base_language_specific_${LANG}/subtask_1/_converted/pred_${LANG}_${DOMAIN}.jsonl \
      experiments/exp2_pretrained_only_base_language_specific_${LANG}/subtask_1/_converted/pred_${LANG}_${DOMAIN}.jsonl \
      experiments/exp3_pretrain_finetune_base_language_specific_${LANG}_finetune/subtask_1/_converted/pred_${LANG}_${DOMAIN}.jsonl \
    -n "Exp1: Direct Fine-tune" "Exp2: Pretrained Only" "Exp3: Pretrained + Fine-tune" \
    -o visualization/heatmaps_png/${LANG}_${DOMAIN} \
    -m both
```

## Notes

- Prediction files should be in the converted format (use `evaluation/convert_predictions_to_eval_format.py` if needed)
- Categories with fewer than `--min_samples` samples are excluded
- The script handles missing predictions gracefully
- CSV files are always generated, even if matplotlib is not available

## Troubleshooting

**Issue**: "matplotlib not available"
- **Solution**: Install with `pip install matplotlib seaborn`, or use CSV files for manual visualization

**Issue**: "No categories with at least X samples"
- **Solution**: Reduce `--min_samples` value or check if predictions match gold data

**Issue**: "Prediction file not found"
- **Solution**: Ensure prediction files are converted using `evaluation/convert_predictions_to_eval_format.py`
