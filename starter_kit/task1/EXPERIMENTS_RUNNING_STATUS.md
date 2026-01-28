# Experiments Running Status

**Started:** 2026-01-27 12:10:54

## Summary

All remaining experiments have been started in the background:

### Experiment 1: Completing Missing Domains (4 tasks)
- ✅ Base/Russian (GPU 0) - Completing laptop domain
- ✅ Base/Ukrainian (GPU 1) - Completing laptop domain  
- ✅ Large/Russian (GPU 2) - Completing laptop domain
- ✅ Large/Ukrainian (GPU 3) - Completing laptop domain

### Experiment 2: Pretrained Only Inference (6 tasks)
- ✅ Base/English (GPU 4)
- ✅ Base/Russian (GPU 0)
- ✅ Base/Ukrainian (GPU 1)
- ✅ Large/English (GPU 2)
- ✅ Large/Russian (GPU 3)
- ✅ Large/Ukrainian (GPU 4)

### Experiment 3: Fine-tuning (6 tasks)
- ✅ Base/English (GPU 0)
- ✅ Base/Russian (GPU 1)
- ✅ Base/Ukrainian (GPU 2)
- ✅ Large/English (GPU 3)
- ✅ Large/Russian (GPU 4)
- ✅ Large/Ukrainian (GPU 0)

**Total:** 16 background processes running

## Monitor Progress

```bash
# Check running processes
ps aux | grep run_experiments.py | grep -v grep

# Check GPU usage
nvidia-smi

# Check logs
ls -lth experiments/logs/*.log | head -20
tail -f experiments/logs/exp1_complete_*.log
tail -f experiments/logs/exp2_*.log
tail -f experiments/logs/exp3_finetune_*.log
```

## Expected Completion

- Experiment 1: ~30-60 minutes per language
- Experiment 2: ~10-20 minutes per language (inference only)
- Experiment 3: ~30-60 minutes per language

**Total estimated time:** 2-4 hours for all experiments
