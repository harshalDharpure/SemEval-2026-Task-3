# Experiment Progress Report

**Generated**: 2026-01-26 20:52

---

## Current Status Summary

### ✅ Running Experiments

| Model | GPU | Status | Runtime | Stage |
|-------|-----|--------|---------|-------|
| **Large** (FacebookAI/xlm-roberta-large) | GPU 0 | 🟢 **Active** | ~41 minutes | **Pretraining** (Epoch in progress) |
| **XL** (facebook/xlm-roberta-xl) | GPU 1 | ❌ **Stopped** | - | Failed (OOM Error) |
| **mDeBERTa** (microsoft/mdeberta-v3-base) | GPU 2 | ❌ **Stopped** | - | Failed (Tokenization Error) |

---

## Detailed Progress

### 1. Large Model (FacebookAI/xlm-roberta-large) - GPU 0

**Status**: ✅ **PRETRAINING IN PROGRESS**

- **Process ID**: 140890
- **Runtime**: ~41 minutes
- **GPU Usage**: 100% (24.3 GB / 40 GB)
- **Stage**: Pretraining Phase
- **Output Directory**: `experiments/exp3_pretrain_finetune_large_language_specific_pretrain/`
- **Configuration**:
  - Batch Size: 4
  - Float16: Enabled
  - Pretraining Epochs: 5
  - Languages: eng, jpn, rus, tat, ukr, zho
  - Domains: restaurant, laptop, finance, hotel

**Next Steps**: After pretraining completes (5 epochs), fine-tuning will begin for each language.

---

### 2. XL Model (facebook/xlm-roberta-xl) - GPU 1

**Status**: ❌ **FAILED - Out of Memory (OOM)**

**Error**: `torch.OutOfMemoryError: CUDA out of memory`

**Issue**: XL model is too large for the current batch size (4) even with float16.

**Possible Solutions**:
1. Reduce batch size to 2 or 1
2. Reduce max_len from 192 to 128
3. Use gradient checkpointing
4. Use a GPU with more memory

**Log Files**:
- `experiments/logs/exp3_xl_restart_20260126_201441.log`
- `experiments/logs/exp3_xl_20260126_201048.log`

---

### 3. mDeBERTa Model (microsoft/mdeberta-v3-base) - GPU 2

**Status**: ❌ **FAILED - Tokenization Error**

**Error**: `ValueError: Error parsing line b'\x0e' in spm.model`

**Issue**: Corrupted model cache file for mDeBERTa tokenizer.

**Possible Solutions**:
1. Clear HuggingFace cache: `rm -rf ~/.cache/huggingface/hub/models--microsoft--mdeberta-v3-base`
2. Re-download the model
3. Try using a different mDeBERTa variant

**Log Files**:
- `experiments/logs/exp3_mdeberta_final_20260126_201324.log`
- `experiments/logs/exp3_mdeberta_cleared_20260126_201418.log`

---

## Results Summary

### Completed Experiments

- **Total Result Files Found**: 25 JSON files with RMSE data
- **Best RMSE So Far**: 
  - Exp1 (Direct Fine-tune): 0.7697 (language/restaurant)
  - Exp3 (Pretrain+Fine-tune): 0.7548 (language/all)

### RMSE Tracking

- **RMSE Results File**: `RMSE_RESULTS.md` (auto-updated)
- **Last Update**: 2026-01-26 20:52:00
- **Tracking Script**: `track_rmse_results.py`

---

## Recommendations

### Immediate Actions

1. **Large Model**: ✅ Continue running - pretraining is progressing normally
2. **XL Model**: ⚠️ Need to fix OOM issue before restarting
3. **mDeBERTa Model**: ⚠️ Need to fix tokenization issue before restarting

### For XL Model Fix

```python
# In config_xl.py, reduce batch size:
batch_size = 2  # or 1
max_len = 128   # reduce from 192
```

### For mDeBERTa Fix

```bash
# Clear cache and re-download
rm -rf ~/.cache/huggingface/hub/models--microsoft--mdeberta-v3-base
# Then restart experiment
```

---

## Next Steps

1. Monitor Large model pretraining progress
2. Fix XL model configuration (reduce batch size)
3. Fix mDeBERTa tokenization issue
4. Restart XL and mDeBERTa experiments once fixed
5. Monitor RMSE results as fine-tuning completes

---

**Last Updated**: 2026-01-26 20:52
