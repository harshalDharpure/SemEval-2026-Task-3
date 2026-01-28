# Code File Locations - Where Models Are Called

## Main Model Calling Files

### 1. **run_experiments.py** - Main Experiment Orchestrator
**Location**: `starter_kit/task1/run_experiments.py`

**Purpose**: This is the main script that orchestrates all experiments. It:
- Calls `pretraining/pretrain.py` for pretraining phase
- Calls `finetuning/finetune.py` for fine-tuning phase
- Manages GPU allocation
- Handles experiment configuration

**Key Functions**:
- `experiment_1_direct_finetune()` - Calls finetune.py directly
- `experiment_3_pretrain_finetune()` - Calls pretrain.py first, then finetune.py

**How it calls models**:
```python
# Line 298-306: Calls pretraining
pretrain_cmd = [
    sys.executable, 'pretraining/pretrain.py',
    '--data_dir', data_dir,
    '--output_dir', pretrain_dir,
    '--model_name', model_name,
    ...
]

# Line 341-349: Calls fine-tuning
finetune_cmd = [
    sys.executable, 'finetuning/finetune.py',
    '--pretrained_model_dir', pretrain_dir,
    '--data_dir', data_dir,
    '--model_name', model_name,
    ...
]
```

---

### 2. **finetuning/finetune.py** - Fine-tuning Script
**Location**: `starter_kit/task1/finetuning/finetune.py`

**Purpose**: Fine-tunes models on task-specific data

**Key Sections**:
- **Line 27-37**: Configuration (CFG class) - **BATCH_SIZE, EPOCHS, EARLY_STOPPING set here**
- **Line 173**: Model initialization: `model = VARoBERTaModel(base_model_name)`
- **Line 201**: Model to device: `model = model.to(CFG.device)`
- **Line 357-399**: Training loop with early stopping
- **Line 389**: Calls `train_epoch()` function

**Model Architecture**: Uses `VARoBERTaModel` from `pretraining/pretrain.py`

---

### 3. **pretraining/pretrain.py** - Pretraining Script
**Location**: `starter_kit/task1/pretraining/pretrain.py`

**Purpose**: Pretrains models on multilingual data

**Key Sections**:
- **Line 22-32**: Configuration (CFG class) - **BATCH_SIZE, EPOCHS set here**
- **Line 316-317**: Model initialization: `model = VARoBERTaModel(CFG.model_name).to(CFG.device)`
- **Line 393-420**: Training loop
- **Line 398**: Calls `train_epoch()` function

**Model Architecture**: Defines `VARoBERTaModel` class (Line 100-150)

---

### 4. **pretraining/pretrain.py** - Model Definition
**Location**: `starter_kit/task1/pretraining/pretrain.py` (Lines 100-150)

**Purpose**: Defines the VARoBERTaModel architecture

**Key Class**: `VARoBERTaModel`
- Inherits from `nn.Module`
- Uses XLM-RoBERTa as base model
- Adds regression heads for Valence and Arousal

---

## Configuration Changes Made

### Batch Size
- **Before**: 1 (base), 2 (large), 1 (xl)
- **After**: 4 (all models)
- **Location**: 
  - `finetuning/finetune.py` line 29
  - `pretraining/pretrain.py` line 25

### Early Stopping Patience
- **Before**: 5 epochs
- **After**: 50 epochs (very high - train until good RMSE)
- **Location**: `finetuning/finetune.py` line 36

### Float16 Mixed Precision
- **Before**: Not used
- **After**: Enabled for all models
- **Location**: 
  - `finetuning/finetune.py` line 37, 201-207
  - `pretraining/pretrain.py` line 32, 317-323

---

## How to Run Experiments

### Experiment 3 (Pretraining + Fine-tuning) - Large Model
```bash
cd starter_kit/task1
python3 run_experiments.py \
    --experiment 3 \
    --model_size large \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 1
```

### Experiment 3 (Pretraining + Fine-tuning) - XL Model
```bash
python3 run_experiments.py \
    --experiment 3 \
    --model_size xl \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 2
```

---

## Current Status

✅ **Code Updated**:
- Batch size: 4 for all models
- Float16: Enabled
- Early stopping: Patience = 50

✅ **Experiments Running**:
- Exp3 Large: GPU 1
- Exp3 XL: GPU 2

---

**Last Updated**: 2026-01-26
