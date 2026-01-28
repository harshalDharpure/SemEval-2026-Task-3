# Experiment Setup and Execution Instructions

**Date**: 2026-01-26  
**Status**: Ready to run (dependencies need to be installed)

---

## Current Status

✅ **GPU Resources Available**:
- 5x NVIDIA A100-PCIE-40GB GPUs
- All GPUs are free (40GB memory each, 0% utilization)
- Perfect for running multiple experiments in parallel

❌ **Dependencies Missing**:
- PyTorch is not installed
- Need to install: `torch`, `transformers`, `numpy`, and other dependencies

---

## Quick Start: Install Dependencies

### Option 1: Using pip (if available)
```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3
pip3 install -r requirements.txt
```

### Option 2: Using conda (if available)
```bash
conda create -n semeval python=3.8
conda activate semeval
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install transformers numpy scikit-learn pandas tqdm
```

### Option 3: Using system package manager
```bash
# May need sudo access
sudo apt install python3-pip
pip3 install torch transformers numpy scikit-learn pandas tqdm
```

---

## Running Large and XL Model Experiments

Once dependencies are installed, you can run the experiments using the provided script:

### Method 1: Using the automated script
```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
bash run_large_xl_experiments.sh
```

This will automatically:
- Start Exp1 (Direct Fine-tuning) with **large** model on GPU 0
- Start Exp3 (Pretraining + Fine-tuning) with **large** model on GPU 1
- Start Exp1 (Direct Fine-tuning) with **xl** model on GPU 2
- Start Exp3 (Pretraining + Fine-tuning) with **xl** model on GPU 3

### Method 2: Manual execution (for more control)

#### Exp1 - Large Model (Direct Fine-tuning)
```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
CUDA_VISIBLE_DEVICES=0 python3 run_experiments.py \
    --experiment 1 \
    --model_size large \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 0 \
    > experiments/logs/exp1_large.log 2>&1 &
```

#### Exp3 - Large Model (Pretraining + Fine-tuning)
```bash
CUDA_VISIBLE_DEVICES=1 python3 run_experiments.py \
    --experiment 3 \
    --model_size large \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 1 \
    > experiments/logs/exp3_large.log 2>&1 &
```

#### Exp1 - XL Model (Direct Fine-tuning)
```bash
CUDA_VISIBLE_DEVICES=2 python3 run_experiments.py \
    --experiment 1 \
    --model_size xl \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 2 \
    > experiments/logs/exp1_xl.log 2>&1 &
```

#### Exp3 - XL Model (Pretraining + Fine-tuning)
```bash
CUDA_VISIBLE_DEVICES=3 python3 run_experiments.py \
    --experiment 3 \
    --model_size xl \
    --data_structure language_specific \
    --languages eng rus ukr jpn tat zho \
    --gpu 3 \
    > experiments/logs/exp3_xl.log 2>&1 &
```

---

## Monitoring Experiments

### Check GPU Usage
```bash
watch -n 5 nvidia-smi
```

### Monitor Log Files
```bash
# Exp1 Large
tail -f /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1/experiments/logs/exp1_large.log

# Exp3 Large
tail -f /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1/experiments/logs/exp3_large.log

# Exp1 XL
tail -f /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1/experiments/logs/exp1_xl.log

# Exp3 XL
tail -f /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1/experiments/logs/exp3_xl.log
```

### Check Running Processes
```bash
ps aux | grep run_experiments
ps aux | grep finetune
ps aux | grep pretrain
```

### Check Experiment Results
```bash
cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1
ls -lh experiments/exp1_direct_finetune_large_language_specific_*/
ls -lh experiments/exp3_va_finetuned_large_language_specific_*/
```

---

## Expected Execution Time

Based on the repository documentation:

- **Large Model**:
  - Per language: ~20-30 minutes
  - All 6 languages: ~2-3 hours
  - Exp3 (with pretraining): +1-2 hours for pretraining

- **XL Model**:
  - Per language: ~40-60 minutes (estimated, longer than large)
  - All 6 languages: ~4-6 hours
  - Exp3 (with pretraining): +2-3 hours for pretraining

**Total estimated time for all 4 experiment sets**: ~8-12 hours

---

## What Each Experiment Does

### Experiment 1 (Direct Fine-tuning)
- Loads base model (xlm-roberta-large or xlm-roberta-xxl)
- Fine-tunes directly on task-specific data (80% training split)
- Generates predictions on 20% test split
- **No pretraining step**

### Experiment 3 (Pretraining + Fine-tuning)
- **Step 1**: Pretrains model on multilingual data (all languages)
  - Trains on eng, rus, ukr, jpn, tat, zho restaurant data
  - Saves pretrained model checkpoint
- **Step 2**: Fine-tunes pretrained model on each language
  - Loads pretrained model
  - Fine-tunes on language-specific data
  - Generates predictions on test split

---

## Output Files

After experiments complete, you'll find:

### Experiment 1 Outputs
```
experiments/exp1_direct_finetune_large_language_specific_eng/
├── results/
│   ├── finetune_eng_restaurant_results.json
│   ├── finetune_eng_restaurant_metrics.csv
│   └── finetune_eng_restaurant_config.json
└── predictions/
    └── pred_eng_restaurant.jsonl
```

### Experiment 3 Outputs
```
experiments/exp3_va_finetuned_large_language_specific_eng/
├── pretrain/  (pretraining checkpoint)
├── finetune/
│   ├── results/
│   └── predictions/
└── predictions/
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"
**Solution**: Install PyTorch and dependencies (see "Quick Start" above)

### Issue: "CUDA out of memory"
**Solution**: 
- The scripts already use batch_size=1 with gradient accumulation
- If still OOM, try running one experiment at a time
- Or reduce the number of parallel experiments

### Issue: "Model not found" (for XL model)
**Solution**: 
- XL model uses `facebook/xlm-roberta-xxl`
- May need to download model first or check HuggingFace access
- Alternative: Use `xlm-roberta-large` instead

### Issue: Experiments hanging or not starting
**Solution**:
- Check if data files exist: `ls data/train_80/`
- Verify GPU availability: `nvidia-smi`
- Check log files for errors: `tail -f experiments/logs/*.log`

---

## Next Steps After Experiments Complete

1. **Evaluate Results**: Run RMSE calculation scripts
2. **Compare Models**: Compare large vs base vs xl model performance
3. **Update Results**: Update `EXPANDED_EXPERIMENTS_RESULTS.md` with new results
4. **Generate Final Predictions**: Use best model for final submission

---

## Summary

**To run experiments**:
1. Install dependencies (PyTorch, transformers, etc.)
2. Run: `bash run_large_xl_experiments.sh`
3. Monitor progress with log files
4. Wait for completion (~8-12 hours)
5. Analyze results

**Current Status**: Scripts ready, waiting for dependency installation.
