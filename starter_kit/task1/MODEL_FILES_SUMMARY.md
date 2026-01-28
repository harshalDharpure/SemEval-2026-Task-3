# Model Files Summary - All Models Separated

**Date**: 2026-01-26  
**Status**: ✅ All models have separate configuration and script files

---

## 📁 Complete File Structure

```
starter_kit/task1/
├── config_large.py              ✅ Config for FacebookAI/xlm-roberta-large
├── config_xl.py                  ✅ Config for facebook/xlm-roberta-xl
├── config_mdeberta.py            ✅ Config for microsoft/mdeberta-v3-base
├── run_experiments.py            ✅ Updated to support all 3 models
├── pretraining/
│   ├── pretrain_large.py        ✅ Separate script for Large model
│   ├── pretrain_xl.py           ✅ Separate script for XL model
│   ├── pretrain_mdeberta.py     ✅ Separate script for mDeBERTa model
│   └── pretrain.py              (Original - kept for reference)
└── finetuning/
    └── finetune.py              ✅ Auto-loads correct config based on model name
```

---

## 🎯 Model Configurations

### 1. Large Model (FacebookAI/xlm-roberta-large)
- **Config File**: `config_large.py`
- **Pretrain Script**: `pretraining/pretrain_large.py`
- **Batch Size**: 4
- **Float16**: Enabled
- **Early Stopping Patience**: 50

### 2. XL Model (facebook/xlm-roberta-xl)
- **Config File**: `config_xl.py`
- **Pretrain Script**: `pretraining/pretrain_xl.py`
- **Batch Size**: 4
- **Float16**: Enabled
- **Early Stopping Patience**: 50

### 3. mDeBERTa Model (microsoft/mdeberta-v3-base)
- **Config File**: `config_mdeberta.py`
- **Pretrain Script**: `pretraining/pretrain_mdeberta.py`
- **Batch Size**: 4
- **Float16**: Enabled
- **Early Stopping Patience**: 50

---

## ⚙️ Common Settings (All Models)

- **Batch Size**: 4
- **Float16 Mixed Precision**: Enabled
- **Early Stopping Patience**: 50 (train until good RMSE)
- **Max Length**: 192
- **Learning Rate**: 1.5e-5
- **Pretrain Epochs**: 5
- **Fine-tune Epochs**: 15 (with early stopping)

---

## 🚀 How to Run Experiments

### Experiment 3 (Pretraining + Fine-tuning)

#### Large Model
```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH"

CUDA_VISIBLE_DEVICES=1 python3 run_experiments.py \
    --experiment 3 \
    --model_size large \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 1 \
    > experiments/logs/exp3_large.log 2>&1 &
```

#### XL Model
```bash
CUDA_VISIBLE_DEVICES=2 python3 run_experiments.py \
    --experiment 3 \
    --model_size xl \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 2 \
    > experiments/logs/exp3_xl.log 2>&1 &
```

#### mDeBERTa Model
```bash
CUDA_VISIBLE_DEVICES=3 python3 run_experiments.py \
    --experiment 3 \
    --model_size mdeberta \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 3 \
    > experiments/logs/exp3_mdeberta.log 2>&1 &
```

---

## 📝 Configuration Details

### config_large.py
```python
class CFG_LARGE:
    model_name = "FacebookAI/xlm-roberta-large"
    batch_size = 4
    use_float16 = True
    early_stopping_patience = 50
    # ... other settings
```

### config_xl.py
```python
class CFG_XL:
    model_name = "facebook/xlm-roberta-xl"
    batch_size = 4
    use_float16 = True
    early_stopping_patience = 50
    # ... other settings
```

### config_mdeberta.py
```python
class CFG_MDEBERTA:
    model_name = "microsoft/mdeberta-v3-base"
    batch_size = 4
    use_float16 = True
    early_stopping_patience = 50
    # ... other settings
```

---

## ✅ Verification

All files are created and ready:
- ✅ `config_large.py` - Large model config
- ✅ `config_xl.py` - XL model config
- ✅ `config_mdeberta.py` - mDeBERTa model config
- ✅ `pretraining/pretrain_large.py` - Large pretrain script
- ✅ `pretraining/pretrain_xl.py` - XL pretrain script
- ✅ `pretraining/pretrain_mdeberta.py` - mDeBERTa pretrain script
- ✅ `run_experiments.py` - Updated to support all 3 models
- ✅ `finetuning/finetune.py` - Auto-loads correct config

---

**Status**: ✅ All models separated, ready to run experiments  
**Last Updated**: 2026-01-26
