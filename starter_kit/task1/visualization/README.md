# Heatmap Visualization for MSE/RMSE by Aspect Category

This directory contains scripts to generate heatmap visualizations showing prediction errors (MSE/RMSE) for different aspect categories across Valence and Arousal dimensions.

## Installation

First, install the required dependencies:

```bash
pip install matplotlib seaborn scikit-learn
```

## Usage

### Single Experiment Heatmap

Generate a heatmap for a specific experiment:

```bash
python visualization/heatmap_aspect_errors.py \
    --test_dir data/test_20 \
    --pred_dir experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1 \
    --output_dir visualization/heatmaps \
    --lang eng \
    --domain restaurant \
    --metric rmse \
    --dimension both
```

### Generate All Heatmaps

Generate heatmaps for all completed experiments:

```bash
python visualization/generate_all_heatmaps.py
```

### Options

- `--test_dir`: Directory with gold test files (by language)
- `--pred_dir`: Directory with prediction files
- `--output_dir`: Output directory for heatmaps (default: `visualization/heatmaps`)
- `--lang`: Specific language to analyze (eng, rus, ukr, jpn, tat, zho). If not specified, analyzes all.
- `--domain`: Specific domain to analyze (restaurant, laptop, finance, hotel). If not specified, analyzes all.
- `--metric`: Metric to visualize - `mse` or `rmse` (default: `rmse`)
- `--dimension`: Dimension to visualize - `valence`, `arousal`, or `both` (default: `both`)
- `--min_samples`: Minimum number of samples per aspect to include (default: 3)

## Output

The script generates PNG heatmap images showing:
- **Rows**: Aspect categories (sorted by frequency)
- **Columns**: Dimensions (Valence, Arousal, or both)
- **Colors**: Error values (higher = worse, using Yellow-Orange-Red colormap)
- **Annotations**: Exact error values for each cell

## Example Output

The heatmaps will be saved as:
- `heatmap_{lang}_{domain}_{metric}_{dimension}.png`

For example:
- `heatmap_eng_restaurant_rmse_both.png` - RMSE for both Valence and Arousal
- `heatmap_eng_restaurant_rmse_valence.png` - RMSE for Valence only
- `heatmap_eng_restaurant_mse_arousal.png` - MSE for Arousal only

## Interpretation

- **Lower values (yellow)**: Better performance for that aspect category
- **Higher values (red)**: Worse performance for that aspect category
- **Aspects with fewer samples** (below `--min_samples`) are excluded to ensure statistical reliability

## Notes

- The script automatically handles prediction file conversion if needed
- Only aspects with at least `min_samples` samples are included
- Aspects are sorted by frequency (most common first)
