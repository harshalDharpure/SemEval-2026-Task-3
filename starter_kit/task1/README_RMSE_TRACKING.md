# RMSE Results Tracking

## Overview

RMSE (Root Mean Squared Error) values are automatically tracked and saved in `RMSE_RESULTS.md`.

## Files

1. **`RMSE_RESULTS.md`** - Main results file (auto-updated)
2. **`track_rmse_results.py`** - Script to scan experiments and extract RMSE values
3. **`monitor_experiments.sh`** - Monitor script that updates RMSE every 5 minutes

## How It Works

The `track_rmse_results.py` script:
1. Scans `experiments/` directory for result JSON files
2. Extracts RMSE values from `final_best_rmse` or `best_rmse` fields
3. Organizes results by experiment type, model, language, and domain
4. Generates a markdown table with all RMSE values

## Manual Update

To manually update RMSE results:

```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
python3 track_rmse_results.py
```

## Automatic Monitoring

To start automatic monitoring (updates every 5 minutes):

```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
./monitor_experiments.sh
```

## Result File Locations

RMSE values are extracted from:
- `experiments/exp{num}_{type}_{model}_{data_structure}_{lang}/results/*.json`

Each fine-tuning run creates:
- `finetune_{lang}_{domain}_results.json` - Contains `final_best_rmse` field

## Viewing Results

```bash
# View full results
cat RMSE_RESULTS.md

# View specific section
grep -A 20 "Large Model" RMSE_RESULTS.md
```

---

**Note**: Results are updated automatically as experiments complete. Check `RMSE_RESULTS.md` for the latest values.
