# Files to Upload to Colab Notebook

## Quick Guide

### 1. Gold Standard File (Test Data)
**Location**: `data/test_20/{lang}/{lang}_{domain}_train_alltasks_test_20.jsonl`

**Examples**:
- `data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl`
- `data/test_20/eng/eng_laptop_train_alltasks_test_20.jsonl`
- `data/test_20/rus/rus_restaurant_train_alltasks_test_20.jsonl`

### 2. Prediction File(s) (From Experiments)
**Location**: `experiments/{exp_dir}/subtask_1/_converted/pred_{lang}_{domain}.jsonl`

**Examples**:
- `experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl`
- `experiments/exp1_direct_finetune_base_language_specific_eng/subtask_1/_converted/pred_eng_restaurant.jsonl`
- `experiments/exp2_pretrained_only_base_language_specific_eng/subtask_1/_converted/pred_eng_restaurant.jsonl`

## Recommended Uploads

### Option 1: Single Model (Best Results)
**Gold File**:
```
data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl
```

**Prediction File**:
```
experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl
```

**Model Name**: `VA-xlm-Roberta-base + Fine-tune`

### Option 2: Compare All 3 Experiments
**Gold File**:
```
data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl
```

**Prediction Files** (upload all 3):
1. `experiments/exp1_direct_finetune_base_language_specific_eng/subtask_1/_converted/pred_eng_restaurant.jsonl`
2. `experiments/exp2_pretrained_only_base_language_specific_eng/subtask_1/_converted/pred_eng_restaurant.jsonl`
3. `experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl`

**Model Names**:
- `Exp1: Direct Fine-tune`
- `Exp2: Pretrained Only`
- `Exp3: Pretrained + Fine-tune`

## File Format Requirements

### Gold File Format:
```json
{"ID": "rest16_quad_dev_100", "Text": "...", "Aspect_VA": [{"Aspect": "food", "VA": "7.62#7.75"}]}
```

### Prediction File Format:
```json
{"id": "rest16_quad_dev_100", "aspect": "food", "valence": 7.8, "arousal": 7.97}
```

**Note**: Prediction files must be in the **converted format** (from `_converted` directory). If you don't have converted files, run:
```bash
python evaluation/convert_predictions_to_eval_format.py experiments/{exp_dir}/subtask_1
```

## Step-by-Step Upload Process

1. **Open Colab Notebook**: Upload `Heatmap_Visualization_Colab.ipynb` to Google Colab

2. **Run Setup Cells**: Install dependencies (automatic)

3. **Upload Gold File**: 
   - Run the "Upload gold standard file" cell
   - Click "Choose Files" and select your gold JSONL file

4. **Upload Prediction File(s)**:
   - Run the "Upload prediction file(s)" cell
   - Click "Choose Files" and select one or more prediction JSONL files
   - You can select multiple files at once for comparison

5. **Set Model Names** (optional):
   - Edit the `MODEL_NAMES` list in the notebook
   - Make sure names match the order of uploaded prediction files

6. **Run Remaining Cells**: Process data and generate heatmaps

7. **Download Images**: Run the download cell to get all PNG files

## Finding Your Files

### List Available Files:
```bash
# List all test files
find data/test_20 -name "*_test_20.jsonl"

# List all prediction files
find experiments -path "*/_converted/pred_*.jsonl"
```

### Check File Format:
```bash
# Check gold file
head -1 data/test_20/eng/eng_restaurant_train_alltasks_test_20.jsonl

# Check prediction file
head -1 experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/subtask_1/_converted/pred_eng_restaurant.jsonl
```

## Troubleshooting

**Issue**: "Prediction file format not recognized"
- **Solution**: Make sure you're using files from `_converted` directory, or convert them first

**Issue**: "No matched samples"
- **Solution**: Check that gold and prediction files are for the same language and domain

**Issue**: "File not found"
- **Solution**: Use absolute paths or make sure files are in the correct directory structure
