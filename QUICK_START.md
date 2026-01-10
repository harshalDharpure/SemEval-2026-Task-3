# Quick Start Guide - Improved DimABSA Model

## Overview
This improved model implements hierarchical Valence-Arousal prediction with skip connections to capture the interdependency between V and A dimensions.

## Setup

1. **Install Dependencies**:
```bash
pip install torch transformers numpy
```

2. **Prepare Data**:
   - Copy training and dev files from `task-dataset/track_a/subtask_3/` to `./data/`
   - Or use the provided training script which does this automatically

## Training

### Single Model Training
```bash
cd "pipeline-based method"

python run_task2\&3_trainer_multilingual.py \
    --task 3 \
    --domain res \
    --language eng \
    --train_data eng_restaurant_train_alltasks.jsonl \
    --infer_data eng_restaurant_dev_task3.jsonl \
    --bert_model_type bert-base-multilingual-uncased \
    --mode train \
    --epoch_num 5 \
    --batch_size 8 \
    --tuning_bert_rate 2e-5 \
    --learning_rate 1e-3 \
    --inference_beta 0.85
```

### Batch Training (All Language-Domain Combinations)
```bash
bash train_all_track_a.sh
```

## Key Improvements

1. **Hierarchical VA Prediction**: Arousal → Valence (with skip connections)
2. **Combined VA Loss**: Accounts for Euclidean distance in VA space
3. **Output Clamping**: Ensures all predictions are in [1.0, 9.0] range
4. **Optimized Hyperparameters**: Tuned for better performance

## Model Architecture

```
Input Text
    ↓
BERT Embeddings
    ↓
    ├─→ FC Layer → Arousal (A)
    │
    └─→ [Skip] + A → FC Layer → Valence (V)
```

## Output Files

After training and inference, predictions are saved to:
- `./tasks/subtask_2/pred_[lang]_[domain].jsonl` (Task 2)
- `./tasks/subtask_3/pred_[lang]_[domain].jsonl` (Task 3)

## Evaluation

The model outputs are ready for submission to the competition. Each prediction file contains:
- **Task 2**: Triplets (Aspect, Opinion, VA)
- **Task 3**: Quadruplets (Aspect, Category, Opinion, VA)

## Tips for Leaderboard Success

1. **Train for more epochs** if you have time (5-10 epochs recommended)
2. **Tune inference_beta** (0.80-0.90) for precision-recall balance
3. **Use larger batch size** if GPU memory allows (8-16)
4. **Try different BERT models**:
   - `bert-base-multilingual-uncased` (default)
   - `xlm-roberta-base` (may require code modifications)
   - Domain-specific models if available

## Troubleshooting

- **Out of Memory**: Reduce batch_size to 4
- **Slow Training**: Reduce epoch_num or use smaller BERT model
- **Poor Results**: Check data paths and ensure data files are correct

## Files Structure

```
pipeline-based method/
├── DimABSAModel.py          # Model architecture
├── run_task2&3_trainer_multilingual.py  # Training script
├── Utils.py                 # Utilities and loss functions
├── DataProcess.py           # Data processing
├── train_all_track_a.sh    # Batch training script
├── IMPROVEMENTS.md         # Detailed improvements
└── QUICK_START.md          # This file
```
