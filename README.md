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
├── run_task2&3_trainer_multilingual.py  # Main training script
├── DataProcess.py               # Data preprocessing utilities
├── Utils.py                     # Helper functions
├── requirements.txt             # Python dependencies
├── train_english_only.sh        # English models training script
├── train_all_track_a.sh         # All Track A models training
├── train_track_a_gpu0.sh        # GPU 0 specific training
├── monitor_training.sh          # Training monitoring script
├── setup_and_train.sh           # Setup and training automation
└── docs/                        # Documentation files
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

After training, predictions are saved to:

- **Task 2**: `tasks/subtask_2/pred_[lang]_[domain].jsonl`
- **Task 3**: `tasks/subtask_3/pred_[lang]_[domain].jsonl`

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

## Training Tips

1. **Memory Management**: If you encounter OOM errors, reduce `batch_size` to 2 or 1
2. **GPU Availability**: The training scripts check GPU availability automatically
3. **English Focus**: Use `train_english_only.sh` for faster training on English datasets
4. **Monitoring**: Use `monitor_training.sh` to track progress without interrupting training

## Dependencies

- Python >= 3.8
- PyTorch >= 1.9.0
- Transformers >= 4.20.0
- NumPy >= 1.21.0

## Performance Improvements

This implementation includes several improvements over the baseline:

1. **Hierarchical VA Prediction**: Captures interdependency between Valence and Arousal
2. **Optimized Hyperparameters**: Tuned learning rates and batch sizes
3. **Memory Efficiency**: GPU memory optimization for large models
4. **Better Convergence**: Combined loss function improves training stability

For detailed information, see:
- [IMPROVEMENTS.md](IMPROVEMENTS.md)
- [KEY_LEARNINGS.md](KEY_LEARNINGS.md)
- [QUICK_START.md](QUICK_START.md)

## Documentation

- [QUICK_START.md](QUICK_START.md) - Quick start guide
- [IMPROVEMENTS.md](IMPROVEMENTS.md) - Model improvements and architecture details
- [KEY_LEARNINGS.md](KEY_LEARNINGS.md) - Key insights and learnings
- [Readme.txt](Readme.txt) - Original starter kit documentation

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{semeval2026-task3,
  title={SemEval-2026 Task 3: Dimensional Aspect-Based Sentiment Analysis},
  author={...},
  booktitle={Proceedings of SemEval-2026},
  year={2026}
}
```

## License

This project is part of the SemEval-2026 competition. Please refer to the competition guidelines for usage terms.

## Contact

For questions or issues, please refer to the [SemEval-2026 Task 3](https://github.com/DimABSA/DimABSA2026) repository.
