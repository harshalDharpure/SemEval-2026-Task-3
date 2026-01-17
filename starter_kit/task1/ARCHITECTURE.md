# Architecture Overview

This document describes how our implementation follows the pipeline architecture shown in the flowchart.

## Architecture Flow

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING DATA                            │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
            ┌───────────────────────┐
            │   80/20 Split         │
            └───────┬───────────────┘
                    │
        ┌───────────┴───────────┐
        │                       │
        ▼                       ▼
  80% Training Data        20% Test Data
  (for experiments)        (labels hidden)
        │
        ├─────────────────────────────────┐
        │                                 │
        ▼                                 ▼
┌──────────────────┐          ┌──────────────────┐
│  PRETRAINING     │          │   FINE-TUNING    │
│  (Multilingual)  │          │   (English)      │
└──────────────────┘          └──────────────────┘
        │                                 │
        │                                 │
        ▼                                 ▼
XLM-RoBERTa-base          VA-RoBERTa (multilingual)
        │                    (from pretraining)
        │                                 │
        ▼                                 │
VA-RoBERTa (multilingual)                 │
        │                                 │
        └──────────────┬──────────────────┘
                       │
                       ▼
            Annotated Results (English)
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
  20% Test Part              External TEST DATA
  (evaluation)               (evaluation)
```

## Implementation Details

### 1. Data Splitting (`data/split_dataset.py`)
- **Input**: Original training data
- **Output**: 
  - `data/train_80/` - 80% for experiments
  - `data/test_20/` - 20% test part (labels hidden)
- **Languages**: English, Japanese, Russian, Ukrainian

### 2. Pretraining (`pretraining/pretrain.py`)
- **Input**: Multilingual data from `data/train_80/`
- **Languages**: English, Japanese, Russian, Ukrainian
- **Base Model**: XLM-RoBERTa-base (multilingual RoBERTa)
- **Output**: `pretraining/models/va_roberta_multilingual_best.pth`
- **Architecture**: 
  - XLM-RoBERTa-base encoder
  - VA regression heads (Valence + Arousal)
  - Trained on multilingual data

### 3. Fine-tuning (`finetuning/finetune.py`)
- **Input**: 
  - Pretrained model from pretraining phase
  - English data from `data/train_80/`
- **Output**: 
  - Fine-tuned models: `finetuning/models/va_roberta_eng_{domain}_best.pth`
  - Predictions: `finetuning/models/subtask_1/pred_eng_{domain}.jsonl`
- **Process**: 
  - Loads pretrained VA-RoBERTa (multilingual)
  - Fine-tunes on English data only
  - Generates annotated results

### 4. Evaluation
- **Internal**: Uses `data/test_20/` (20% split with hidden labels)
- **External**: Can use official TEST DATA for final evaluation

## Key Components

### Model Architecture
```python
VARoBERTaModel:
  - Base: XLM-RoBERTa-base (multilingual transformer)
  - Pooling: Mean pooling over sequence
  - Heads: 
    - Valence regression head
    - Arousal regression head
```

### Data Flow
1. **Pretraining**: Multilingual → General VA understanding
2. **Fine-tuning**: English → Domain-specific specialization
3. **Inference**: English text → VA predictions

## Running the Pipeline

Use `run_pipeline.py` to execute the complete flow:

```bash
python run_pipeline.py \
    --data_dir /path/to/original/data \
    --pretrain_langs eng jpn rus ukr \
    --finetune_lang eng \
    --domains restaurant laptop
```

This will:
1. Split data (80/20)
2. Pretrain multilingual model
3. Fine-tune on English
4. Generate predictions

## Alignment with Flowchart

[OK] **Matches the flowchart architecture:**
- 80/20 data split
- Multilingual pretraining (4 languages)
- English fine-tuning
- Evaluation on test split
- Model progression: RoBERTa → VA-RoBERTa

The implementation correctly follows the two-stage training approach shown in the flowchart.
