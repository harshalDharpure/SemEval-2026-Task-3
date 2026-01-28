# Fixes Applied to XL and mDeBERTa Models

**Date**: 2026-01-26 20:55

---

## XL Model Fixes

### Problem
- **Error**: `torch.OutOfMemoryError: CUDA out of memory`
- **Cause**: XL model too large for batch_size=4 and max_len=192

### Solution Applied
**File**: `config_xl.py`

**Changes**:
```python
# Before:
max_len = 192
batch_size = 4

# After:
max_len = 128  # Reduced from 192 to save memory
batch_size = 2  # Reduced from 4 to save memory
```

**Additional**: Added `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` environment variable to help with memory fragmentation.

---

## mDeBERTa Model Fixes

### Problem
- **Error**: `ValueError: Error parsing line b'\x0e' in spm.model`
- **Cause**: Corrupted HuggingFace model cache

### Solution Applied
1. **Cleared corrupted cache**:
   ```bash
   rm -rf ~/.cache/huggingface/hub/models--microsoft--mdeberta-v3-base
   ```

2. **Model will be re-downloaded** automatically on next run

---

## Restart Status

### XL Model
- ✅ **Configuration updated**: batch_size=2, max_len=128
- ✅ **Experiment restarted**: GPU 1
- ✅ **Status**: Running (GPU 1 at 100% utilization)

### mDeBERTa Model
- ✅ **Cache cleared**: Ready for fresh download
- ✅ **Experiment restarted**: GPU 2
- ⏳ **Status**: Starting (downloading model)

---

## Expected Improvements

### XL Model
- Should fit in GPU memory with reduced batch size and max_len
- Training will be slower but should complete successfully
- Memory usage should be ~50% of previous attempt

### mDeBERTa Model
- Fresh model download should resolve tokenization errors
- Should start pretraining normally

---

## Monitoring

Check progress with:
```bash
# XL Model
tail -f experiments/logs/exp3_xl_fixed_*.log

# mDeBERTa Model
tail -f experiments/logs/exp3_mdeberta_fixed_*.log

# GPU Usage
nvidia-smi
```

---

**Last Updated**: 2026-01-26 20:55
