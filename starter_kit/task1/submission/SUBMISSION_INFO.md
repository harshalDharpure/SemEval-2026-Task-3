# Subtask 1 (DimASR) Submission Information

## Submission File
- **Zip File**: `subtask_1_submission.zip`
- **Location**: `starter_kit/task1/subtask_1_submission.zip`

## Contents
The zip file contains the `subtask_1/` folder with the following prediction files:

1. **pred_eng_restaurant.jsonl** - English restaurant predictions (457 records)
2. **pred_rus_restaurant.jsonl** - Russian restaurant predictions
3. **pred_ukr_restaurant.jsonl** - Ukrainian restaurant predictions

## Model Details
- **Experiment**: Experiment 3 (VA-XLM-Roberta Pretrained + Fine-tuned)
- **Model**: XLM-RoBERTa-base with VA regression heads
- **Training Strategy**: Multilingual pretraining (eng, rus, ukr) → Fine-tuning on 80% training data
- **Performance** (on 20% test split):
  - English: RMSE = 0.62
  - Russian: RMSE = 0.58
  - Ukrainian: RMSE = 0.60

## Format Verification
All files follow the Subtask 1 format:
```json
{"ID": "...", "Text": "...", "Aspect_VA": [{"Aspect": "...", "VA": "V#A"}]}
```

VA format: "V#A" with 2 decimal places (e.g., "7.71#7.92")
VA range: 1.00 to 9.00
File naming: `pred_[lang]_[domain].jsonl`

## Ready for Submission
The zip file is ready to upload to the competition platform.

---

**Generated**: 2026-01-17
**Model**: Best performing model from Experiment 3 (base)
