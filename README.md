# SemEval-2026 Task 3: Dimensional Aspect-Based Sentiment Analysis (DimABSA)

This repository contains the implementation for **Task 2 (DimASTE)** and **Task 3 (DimASQP)** of the SemEval-2026 Track A competition.

## Overview

The model implements hierarchical Valence-Arousal (VA) prediction with skip connections for multilingual dimensional aspect-based sentiment analysis. It supports:

- **Task 2**: Triplet Extraction (Aspect, Opinion, VA)
- **Task 3**: Quadruplet Extraction (Aspect, Category, Opinion, VA)

## Features

- **Hierarchical VA Prediction**: Arousal → Valence with skip connections
- **Combined VA Loss**: Accounts for Euclidean distance in VA space
- **Output Clamping**: Ensures all predictions are in [1.0, 9.0] range
- **Multilingual Support**: Works with English, Chinese, and Japanese
- **Optimized for GPU**: Includes memory-efficient training scripts

## Project Structure

```
.
├── DimABSAModel.py              # Model architecture
├── run_task2&3_trainer_multilingual.py  
|--- tasA_main_code_file.py # Main training script
├── DataProcess.py               # Data preprocessing utilities
├── Utils.py                     # Helper functions
├── requirements.txt             # Python dependencies

```

## Quick Start

### 1. Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

Place your training and development data files in the `data/` directory:

```
data/
├── eng_restaurant_train_alltasks.jsonl
├── eng_restaurant_dev_task3.jsonl
├── eng_laptop_train_alltasks.jsonl
├── eng_laptop_dev_task3.jsonl
└── ...
```

### 3. Train Models

#### English Models Only (Recommended for English focus)

```bash
bash train_english_only.sh
```

This script will:
- Train English Restaurant model
- Train English Laptop model
- Use optimized batch sizes for memory efficiency
- Generate predictions for both Task 2 and Task 3

#### All Track A Models

```bash
bash train_all_track_a.sh
```

#### Single Model Training

```bash
python run_task2\&3_trainer_multilingual.py \
    --task 3 \
    --domain res \
    --language eng \
    --train_data eng_restaurant_train_alltasks.jsonl \
    --infer_data eng_restaurant_dev_task3.jsonl \
    --bert_model_type bert-base-multilingual-uncased \
    --mode train \
    --epoch_num 5 \
    --batch_size 4 \
    --learning_rate 1e-3 \
    --tuning_bert_rate 2e-5 \
    --inference_beta 0.85
```

### 4. Monitor Training

```bash
# Quick status check
bash monitor_training.sh

# Continuous monitoring
watch -n 5 bash monitor_training.sh

# View live logs
tail -f log/training_english_only_*.log
```

## Model Architecture

The model uses a hierarchical approach to predict Valence-Arousal scores:

```
BERT Embeddings
    │
    ├─→ FC Layer → Arousal (A)
    │
    └─→ [Skip Connection] + A → FC Layer → Valence (V)
```

**Key Components:**
- BERT-based embeddings (bert-base-multilingual-uncased)
- Hierarchical prediction: Arousal first, then Valence
- Skip connections from embeddings to Valence prediction
- Combined loss function for VA space optimization

## Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--task` | Task type: 2 (Triplet) or 3 (Quadruplet) | 3 |
| `--domain` | Domain: res, lap, hot, fin | res |
| `--language` | Language: eng, zho, jpn | eng |
| `--batch_size` | Training batch size | 4 |
| `--epoch_num` | Number of training epochs | 5 |
| `--learning_rate` | Learning rate for non-BERT parameters | 1e-3 |
| `--tuning_bert_rate` | Learning rate for BERT fine-tuning | 2e-5 |
| `--inference_beta` | Confidence threshold for prediction | 0.85 |
| `--mode` | Operation mode: train, inference | train |

## Output Files

After training, the following files are generated:

### Predictions
- **Task 2**: `tasks/subtask_2/pred_[lang]_[domain].jsonl`
- **Task 3**: `tasks/subtask_3/pred_[lang]_[domain].jsonl`

### Training Results (JSON)
Training results are automatically saved to JSON files after each epoch for easy monitoring:

- **Task 2 & 3**: `results/[model_name]_training_results.json`
  - Contains per-epoch metrics (losses, validation F1, precision, recall)
  - Includes best model information and training summary
  - Updated after each epoch for real-time progress tracking
  - **Note**: Training validation uses categorical F1 for monitoring. For official evaluation, use the evaluation script below.

- **Task 1**: `results/finetune_[lang]_[domain]_results.json`
  - Contains per-epoch metrics (train loss, validation loss, RMSE)
  - Includes best model information and training summary

## Evaluation

### Official Evaluation Scripts

For **official SemEval 2026 Task 3 evaluation**, use the provided evaluation scripts:

- **Subtask 1 (DimASR)**: Uses RMSE for VA prediction
  ```bash
  python evaluation_script/metrics_subtask_1_2_3.py \
    --pred_data_path predictions.jsonl \
    --gold_data_path gold.jsonl \
    --task 1
  ```

- **Subtasks 2 & 3 (DimASTE & DimASQP)**: Uses **Continuous F1 (cF1)** as specified in the competition
  ```bash
  python evaluation_script/metrics_subtask_1_2_3.py \
    --pred_data_path predictions.jsonl \
    --gold_data_path gold.jsonl \
    --task 2  # or --task 3
  ```

The continuous F1 metric accounts for VA prediction error:
- **cTP** = 1 - dist(VA_pred, VA_gold) / D_max where D_max = √128
- **cPrecision** = cTP_total / (TP_cat + FP_cat)
- **cRecall** = cTP_total / (TP_cat + FN_cat)
- **cF1** = 2 × cPrecision × cRecall / (cPrecision + cRecall)

**Important**: The training script's validation uses categorical F1 for monitoring. Always use the official evaluation script for final metrics that match the competition requirements.

**Example Output Format:**

**Task 2 (Triplet):**
```json
{
  "ID": "res_dev_1",
  "Triplet": [
    {"Aspect": "food", "Opinion": "great", "VA": "7.80#7.20"}
  ]
}
```

**Task 3 (Quadruplet):**
```json
{
  "ID": "res_dev_1",
  "Quadruplet": [
    {"Aspect": "food", "Category": "FOOD#QUALITY", "Opinion": "great", "VA": "7.80#7.20"}
  ]
}
```
