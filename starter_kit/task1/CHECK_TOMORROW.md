# Check Tomorrow Morning 🌅

## Quick Status Check

When you return, run these commands to check experiment status:

```bash
cd starter_kit/task1
source venv/bin/activate

# Quick status check
bash check_experiments.sh

# Or detailed monitoring
bash monitor_experiments.sh
```

## What to Look For

### [OK] If Experiments Completed Successfully:

1. **Results Table Created**:
   ```bash
   cat experiments/experiment_results.csv
   ```

2. **Best Models Selected**:
   ```bash
   cat experiments/submission/best_models.json
   ```

3. **All Experiment Results**:
   ```bash
   find experiments -name "*_results_*.json" | wc -l
   # Should show 9 files (3 experiments × 3 languages)
   ```

### IN PROGRESS If Experiments Still Running:

- Check GPU usage: `nvidia-smi`
- View progress: `tail -f experiments_*.log`
- Check latest results: `bash monitor_experiments.sh`

### [WARN] If Experiments Stopped:

- Check log for errors: `tail -100 experiments_*.log`
- Restart if needed: `bash run_experiments_gpu.sh`

## Expected Results Structure

```
experiments/
├── exp1_direct_finetune/      # Experiment 1 results
│   ├── eng_restaurant/
│   ├── rus_restaurant/
│   └── ukr_restaurant/
├── exp2_va_pretrained/         # Experiment 2 results
│   ├── eng_restaurant/
│   ├── rus_restaurant/
│   └── ukr_restaurant/
├── exp3_va_finetuned/          # Experiment 3 results
│   ├── eng_restaurant/
│   ├── rus_restaurant/
│   └── ukr_restaurant/
├── submission/                 # Best models
│   ├── best_models.json
│   └── best_models_table.csv
└── experiment_results.csv      # Complete comparison
```

## Key Files to Review

1. **Comparison Table**: `experiments/experiment_results.csv`
   - Shows all experiments side-by-side
   - Compare RMSE, PCC_V, PCC_A for each

2. **Best Models**: `experiments/submission/best_models.json`
   - Best model selected per language
   - Use these for final submission

3. **Individual Results**: Each experiment has separate JSON/CSV files
   - Located in `experiments/exp*/{lang}_restaurant/results/`

## Next Steps After Review

1. **Review Results**: Check which experiment performed best
2. **Generate Test Predictions**: Use best models on TEST data
3. **Prepare Submission**: Organize predictions for submission

## Troubleshooting

If something went wrong:
- Check log: `tail -200 experiments_*.log`
- Check if process still running: `ps aux | grep run_all_experiments`
- Restart if needed: `bash run_experiments_gpu.sh`

---

**Sleep well! Everything is running in the background. 🌙**
