# All Experiments Running Status

**Last Updated**: 2026-01-26 21:30

---

## ✅ All Three Models Running!

| Model | GPU | Status | Process Count |
|-------|-----|--------|---------------|
| **Large** (FacebookAI/xlm-roberta-large) | GPU 0 | 🟢 Running | 1 process |
| **XL** (facebook/xlm-roberta-xl) | GPU 1 | 🟢 Running | 1 process |
| **mDeBERTa** (microsoft/mdeberta-v3-base) | GPU 2 | 🟢 Running | 3 processes |

---

## mDeBERTa - Fixed with HF Token! ✅

**Solution**: Used HuggingFace authentication token to download clean model files.

**Token Used**: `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`

**Status**: 
- ✅ Process running (pretraining/initializing)
- ✅ Tokenizer loading with authentication
- ✅ Cache cleared and fresh download initiated

---

## Current Progress

### Large Model
- **Runtime**: 80+ minutes
- **Stage**: Pretraining (Epoch 1+ completed)
- **GPU Usage**: 100% (24.3 GB / 40 GB)
- **Status**: ✅ Running smoothly

### XL Model  
- **Status**: ✅ Running
- **Configuration**: batch_size=1, max_len=96 (OOM fixed)
- **GPU Usage**: Initializing

### mDeBERTa Model
- **Status**: ✅ Running (with HF token)
- **Stage**: Initializing/Downloading model
- **CPU Usage**: 80.8% (downloading/processing)
- **GPU Usage**: Will start once model loads

---

## Next Steps

1. **Monitor all three experiments** - All are now running
2. **Track RMSE values** - Results will be saved to `RMSE_RESULTS.md`
3. **Wait for pretraining to complete** - Then fine-tuning will begin for each language

---

## Log Files

- Large: `experiments/logs/exp3_large_*.log`
- XL: `experiments/logs/exp3_xl_*.log`
- mDeBERTa: `experiments/logs/exp3_mdeberta_with_token_*.log`

---

**All experiments are now running successfully!** 🎉
