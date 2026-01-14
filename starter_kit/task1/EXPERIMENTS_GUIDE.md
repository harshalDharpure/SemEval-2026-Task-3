# Experiments Guide

This guide explains how to run all experiments according to the experiment table.

## Experiment Table

| Models | Size | Data | Result (eng) | Result (other lang) |
|--------|------|------|--------------|---------------------|
| xlm-Roberta Fine-tuned in 80% train data for language XX | base | 20% | ... | ... |
| VA-xlm-Roberta | base | 20% | ... | ... |
| VA-xlm-Roberta + Fine-tune in 80% train data for language XX | base | 20% | ... | ... |
| Submission (best model from above) | base | TEST | ... | ... |

## Experiment Descriptions

### Experiment 1: Direct Fine-tuning
**Model**: xlm-Roberta Fine-tuned in 80% train data for language XX
- **Approach**: Fine-tune base xlm-Roberta model directly on each language
- **No pretraining**: Uses base model without VA pretraining
- **Evaluation**: Test on 20% test data

### Experiment 2: VA-xlm-Roberta (Pretrained Only)
**Model**: VA-xlm-Roberta
- **Approach**: Use pretrained multilingual VA-xlm-Roberta model
- **No fine-tuning**: Direct inference without language-specific adaptation
- **Evaluation**: Test on 20% test data

### Experiment 3: VA-xlm-Roberta + Fine-tuning
**Model**: VA-xlm-Roberta + Fine-tune in 80% train data for language XX
- **Approach**: Pretrain multilingual VA model, then fine-tune on each language
- **Two-stage**: Pretraining → Language-specific fine-tuning
- **Evaluation**: Test on 20% test data

### Experiment 4: Submission
**Model**: Best model from experiments 1-3
- **Selection**: Choose best performing model per language based on 20% test results
- **Evaluation**: Final evaluation on TEST data

## Running Experiments

### Option 1: Run All Experiments Automatically

```bash
cd starter_kit/task1
source venv/bin/activate
bash run_experiments_gpu.sh
```

This will:
1. Run pretraining (if needed for exp 2 & 3)
2. Run all 3 experiments for each language
3. Evaluate on 20% test data
4. Select best models
5. Save results to separate files

### Option 2: Run Experiments Individually

```bash
# Step 1: Pretraining (for experiments 2 & 3)
python3 pretraining/pretrain.py \
    --data_dir data/train_80 \
    --output_dir pretraining/models \
    --languages eng rus ukr \
    --domains restaurant \
    --model_name xlm-roberta-base

# Step 2: Experiment 1 (Direct fine-tuning)
python3 run_all_experiments.py --experiments 1 --languages eng rus ukr

# Step 3: Experiment 2 (VA pretrained only)
python3 run_all_experiments.py --experiments 2 --languages eng rus ukr

# Step 4: Experiment 3 (VA + Fine-tuning)
python3 run_all_experiments.py --experiments 3 --languages eng rus ukr

# Step 5: Collect results and select best
python3 run_all_experiments.py --experiments all --skip_pretraining
```

### Option 3: Run Specific Experiment

```bash
# Run only experiment 1 for English
python3 run_all_experiments.py \
    --experiments 1 \
    --languages eng \
    --domains restaurant
```

## Output Structure

```
experiments/
├── exp1_direct_finetune/      # Experiment 1 results
│   ├── eng_restaurant/
│   │   ├── results/           # Training results (JSON, CSV, logs)
│   │   └── subtask_1/         # Predictions
│   └── rus_restaurant/
│       └── ...
├── exp2_va_pretrained/        # Experiment 2 results
│   └── ...
├── exp3_va_finetuned/          # Experiment 3 results
│   └── ...
├── submission/                 # Best model selection
│   ├── best_models.json       # Best models per language
│   └── best_models_table.csv  # Summary table
└── experiment_results.csv      # Complete results table
```

## Results Table Format

The `experiment_results.csv` contains:

| Column | Description |
|--------|-------------|
| experiment | exp1, exp2, or exp3 |
| model | Model description |
| size | base |
| language | eng, rus, ukr |
| domain | restaurant |
| data | 20% |
| best_rmse | Best validation RMSE during training |
| eval_rmse_va | RMSE on 20% test data |
| eval_pcc_v | Pearson correlation for Valence |
| eval_pcc_a | Pearson correlation for Arousal |
| best_epoch | Epoch with best validation RMSE |
| output_dir | Path to experiment results |

## Monitoring Training

```bash
# View experiment log
tail -f experiments_*.log

# Check GPU usage
watch -n 1 nvidia-smi

# Check process status
ps aux | grep run_all_experiments

# View results as they're generated
watch -n 5 "ls -lt experiments/*/results/ | head -10"
```

## Best Model Selection

After all experiments complete, the script automatically:
1. Evaluates all predictions on 20% test data
2. Compares RMSE scores across experiments
3. Selects best model per language
4. Saves to `experiments/submission/best_models.json`

The best model is selected based on **lowest RMSE_VA** on the 20% test data.

## Submission Preparation

Once best models are selected:

1. **Review best models**:
   ```bash
   cat experiments/submission/best_models.json
   ```

2. **Generate predictions on TEST data** using best models

3. **Organize submission files** according to competition format

## Notes

- All experiments use **base** model size (xlm-roberta-base)
- Evaluation is done on **20%** test split
- Final submission uses **TEST** data
- Results are saved in separate timestamped files for tracking
- Each experiment can be run independently

## Time Estimates

- **Pretraining**: ~30-60 minutes (multilingual, 5 epochs)
- **Experiment 1**: ~10-20 minutes per language (direct fine-tuning)
- **Experiment 2**: ~2-5 minutes per language (inference only)
- **Experiment 3**: ~10-20 minutes per language (pretrained + fine-tuning)

**Total time for all experiments**: ~2-4 hours (depending on GPU)
