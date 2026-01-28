# Experiment Status

**Last Updated**: 2026-01-26 20:10

## Currently Running Experiments

### Experiment 3: Pretraining + Fine-tuning

| Model | GPU | Status | Log File |
|-------|-----|--------|----------|
| **Large** (FacebookAI/xlm-roberta-large) | GPU 0 | 🟢 Running | `experiments/logs/exp3_large_*.log` |
| **XL** (facebook/xlm-roberta-xl) | GPU 1 | 🟢 Running | `experiments/logs/exp3_xl_*.log` |
| **mDeBERTa** (microsoft/mdeberta-v3-base) | GPU 2 | 🟢 Running | `experiments/logs/exp3_mdeberta_*.log` |

## Configuration

- **Batch Size**: 4
- **Float16 Mixed Precision**: Enabled
- **Early Stopping Patience**: 50 epochs
- **Pretraining Epochs**: 5
- **Fine-tuning Epochs**: 15 (with early stopping)
- **Data Structure**: Language-specific
- **Languages**: eng, rus, ukr, jpn, tat, zho

## RMSE Results Tracking

RMSE values are automatically tracked and saved in:
- **File**: `RMSE_RESULTS.md`
- **Update Script**: `track_rmse_results.py`
- **Monitor Script**: `monitor_experiments.sh` (updates every 5 minutes)

## How to Check Status

```bash
# Check running processes
ps aux | grep run_experiments | grep -v grep

# Check latest logs
tail -f experiments/logs/exp3_large_*.log
tail -f experiments/logs/exp3_xl_*.log
tail -f experiments/logs/exp3_mdeberta_*.log

# Update RMSE results manually
python3 track_rmse_results.py

# View RMSE results
cat RMSE_RESULTS.md
```

## Expected Output Locations

Results will be saved in:
- `experiments/exp3_pretrain_finetune_{model}_{data_structure}_pretrain/` - Pretraining results
- `experiments/exp3_pretrain_finetune_{model}_{data_structure}_finetune/results/` - Fine-tuning results (per language/domain)

Each fine-tuning run will create:
- `finetune_{lang}_{domain}_results.json` - Full training results with RMSE
- `finetune_{lang}_{domain}_results.csv` - CSV format
- `finetune_{lang}_{domain}_log_*.txt` - Training log

---

**Note**: Experiments are running in the background. Use `nvidia-smi` to monitor GPU usage.
