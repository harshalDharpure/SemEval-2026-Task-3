# Heatmap Visualization - Generation Summary

## ✅ Successfully Generated

**60 CSV files** have been generated with aspect-level error data (MSE/RMSE) for all experiments.

## 📁 Output Location

All CSV files are located in: `visualization/heatmaps_csv/`

## 📊 File Naming Convention

Files are named as: `heatmap_{lang}_{domain}_{metric}.csv`

Examples:
- `heatmap_eng_restaurant_rmse.csv` - English restaurant domain, RMSE metric
- `heatmap_rus_restaurant_rmse.csv` - Russian restaurant domain, RMSE metric
- `heatmap_jpn_finance_rmse.csv` - Japanese finance domain, RMSE metric

## 📋 CSV File Structure

Each CSV file contains:
- **Aspect Category**: The aspect term (e.g., "food", "service", "staff")
- **Sample Count**: Number of samples for that aspect
- **Valence RMSE**: Root Mean Squared Error for valence predictions
- **Arousal RMSE**: Root Mean Squared Error for arousal predictions
- **Average RMSE**: Average of valence and arousal RMSE

## 📈 How to Create Heatmaps

### Option 1: Excel/Google Sheets

1. **Open the CSV file** in Excel or Google Sheets
2. **Select the data** (Aspect Category, Valence RMSE, Arousal RMSE columns)
3. **Create a heatmap**:
   - **Excel**: Home → Conditional Formatting → Color Scales
   - **Google Sheets**: Format → Conditional formatting → Color scale
4. **Customize colors**: Lower values = green/yellow, Higher values = red

### Option 2: Python with Matplotlib (if installed)

If you have matplotlib and seaborn installed:

```bash
pip install matplotlib seaborn
python visualization/heatmap_aspect_errors.py \
    --test_dir data/test_20 \
    --pred_dir experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1 \
    --output_dir visualization/heatmaps \
    --lang eng \
    --domain restaurant \
    --metric rmse \
    --dimension both
```

This will generate PNG heatmap images automatically.

## 🔍 Sample Data

Here's a sample from `heatmap_eng_restaurant_rmse.csv`:

| Aspect Category | Sample Count | Valence RMSE | Arousal RMSE | Average RMSE |
|----------------|--------------|--------------|--------------|--------------|
| NULL | 172 | 1.7262 | 1.2675 | 1.4968 |
| food | 55 | 1.6703 | 1.1763 | 1.4233 |
| service | 51 | 1.9361 | 0.9542 | 1.4452 |
| place | 39 | 2.0922 | 0.9900 | 1.5411 |
| decor | 9 | 0.8781 | 0.6534 | 0.7657 |

## 📊 Interpretation

- **Lower RMSE values**: Better prediction performance for that aspect
- **Higher RMSE values**: Worse prediction performance for that aspect
- **Aspects with fewer samples** (below 3) are excluded for statistical reliability
- **Aspects are sorted** by frequency (most common first)

## 🎯 Use Cases

1. **Identify problematic aspects**: Find which aspect categories have highest errors
2. **Compare dimensions**: See if valence or arousal is harder to predict
3. **Domain analysis**: Compare performance across different domains
4. **Language comparison**: Compare aspect-level errors across languages
5. **Model comparison**: Compare aspect-level errors across experiments

## 📝 Notes

- Only aspects with at least 3 samples are included
- Files are generated for all completed experiments (Exp1, Exp2, Exp3)
- Both base and large models are included
- All available languages and domains are processed

## 🔄 Regenerating Heatmaps

To regenerate CSV files:

```bash
python visualization/generate_all_heatmaps_csv.py
```

To generate for a specific experiment:

```bash
python visualization/heatmap_aspect_errors_csv.py \
    --test_dir data/test_20 \
    --pred_dir experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1 \
    --output_dir visualization/heatmaps_csv \
    --lang eng \
    --domain restaurant \
    --metric rmse
```

---

**Generated**: 2026-01-27  
**Total CSV files**: 60  
**Status**: ✅ Complete
