# Expanded Experiments Results - Complete Matrix

**Status**: In Progress  
**Last Updated**: 2026-01-22

This file tracks results from the **expanded experiment matrix** including:
- All model sizes (base, large, xl, mbert, mdeberta)
- Both data structures (language-specific, multilingual shuffled)
- All 6 languages (eng, jpn, rus, tat, ukr, zho)
- All experiment types (Exp1: Direct Fine-tuning, Exp3: Pretraining + Fine-tuning)

**Note**: This is separate from the initial experiments documented in `EXPERIMENTS_COMPARISON_TABLE.md`.

---

## Experiment 1: Direct Fine-tuning

### 1.1 Language-Specific Data Structure

| Model | Languages | Status | RMSE (eng) | RMSE (rus) | RMSE (ukr) | RMSE (jpn) | RMSE (tat) | RMSE (zho) | Best Epoch |
|-------|-----------|--------|------------|------------|------------|------------|------------|------------|------------|
| base | eng, jpn, rus, tat, ukr, zho | ✅ **COMPLETE** | 0.8518 | 0.9793 | 1.1747 | 0.5783 | 1.3387 | 0.6090 | - |
| large | eng, jpn, rus, tat, ukr, zho | 🔄 **RUNNING** | - | - | - | - | - | - | - |
| xl | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |
| mbert | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |
| mdeberta | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |

### 1.2 Multilingual Shuffled Data Structure

| Model | Status | Overall RMSE | Best Epoch | Notes |
|-------|--------|---------------|------------|-------|
| base | 🔄 **RUNNING** | - | - | Started on GPU 4 |
| large | ⏳ PENDING | - | - | - |
| xl | ⏳ PENDING | - | - | - |
| mbert | ⏳ PENDING | - | - | - |
| mdeberta | ⏳ PENDING | - | - | - |

---

## Experiment 3: Pretraining + Fine-tuning

### 3.1 Language-Specific Data Structure

| Model | Languages | Status | RMSE (eng) | RMSE (rus) | RMSE (ukr) | RMSE (jpn) | RMSE (tat) | RMSE (zho) | Best Epoch |
|-------|-----------|--------|------------|------------|------------|------------|------------|------------|------------|
| base | eng, jpn, rus, tat, ukr, zho | 🔄 **RUNNING** | - | - | - | 0.4787 | 1.2427 | 0.4844 | - |
| large | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |
| xl | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |
| mbert | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |
| mdeberta | eng, jpn, rus, tat, ukr, zho | ⏳ PENDING | - | - | - | - | - | - | - |

### 3.2 Multilingual Shuffled Data Structure

| Model | Status | Overall RMSE | Best Epoch | Notes |
|-------|--------|---------------|------------|-------|
| base | ⏳ PENDING | - | - | - |
| large | ⏳ PENDING | - | - | - |
| xl | ⏳ PENDING | - | - | - |
| mbert | ⏳ PENDING | - | - | - |
| mdeberta | ⏳ PENDING | - | - | - |

---

## Currently Running Experiments

| Experiment | Model | Data Structure | Languages | GPU | Log File |
|------------|-------|----------------|-----------|-----|----------|
| Exp1 | large | language_specific | eng, rus, ukr | GPU 2 | `experiments/exp1_large_eng_rus_ukr.log` |
| Exp1 | large | language_specific | jpn, tat, zho | GPU 2 | `experiments/exp1_large_jpn_tat_zho.log` |
| Exp1 | base | multilingual_shuffled | - | GPU 4 | `experiments/exp1_base_multilingual.log` |
| Exp3 | base | language_specific | eng, rus, ukr | GPU 3 | `experiments/exp3_base_eng_rus_ukr.log` |
| Exp3 | base | language_specific | jpn, tat, zho | GPU 3 | `experiments/exp3_base_jpn_tat_zho.log` |

---

## Detailed Results by Language

### English (eng)
| Experiment | Model | Data Structure | RMSE | Status |
|------------|-------|----------------|------|--------|
| Exp1 | base | language_specific |  0.8518  | ✅ Complete |
| Exp1 | large | language_specific | - | 🔄 Running |
| Exp1 | base | multilingual_shuffled | - | 🔄 Running |
| Exp3 | base | language_specific | - | 🔄 Running |

### Russian (rus)
| Experiment | Model | Data Structure | RMSE | Status |
|------------|-------|----------------|------|--------|
| Exp1 | base | language_specific |  0.9793  | ✅ Complete |
| Exp1 | large | language_specific | - | 🔄 Running |
| Exp1 | base | multilingual_shuffled | - | 🔄 Running |
| Exp3 | base | language_specific | - | 🔄 Running |

### Ukrainian (ukr)
| Experiment | Model | Data Structure | RMSE | Status |
|------------|-------|----------------|------|--------|
| Exp1 | base | language_specific |  1.1747  | ✅ Complete |
| Exp1 | large | language_specific | - | 🔄 Running |
| Exp1 | base | multilingual_shuffled | - | 🔄 Running |
| Exp3 | base | language_specific | - | 🔄 Running |

### Japanese (jpn)
| Experiment | Model | Data Structure | RMSE | Status |
|------------|-------|----------------|------|--------|
| Exp1 | base | language_specific |  0.5783  | ✅ Complete |
| Exp1 | large | language_specific | - | 🔄 Running |
| Exp1 | base | multilingual_shuffled | - | 🔄 Running |
| Exp3 | base | language_specific |  0.4787  | ✅ Complete |

### Tatar (tat)
| Experiment | Model | Data Structure | RMSE | Status |
|------------|-------|----------------|------|--------|
| Exp1 | base | language_specific |  1.3387  | ✅ Complete |
| Exp1 | large | language_specific | - | 🔄 Running |
| Exp1 | base | multilingual_shuffled | - | 🔄 Running |
| Exp3 | base | language_specific |  1.2427  | ✅ Complete |

### Chinese (zho)
| Experiment | Model | Data Structure | RMSE | Status |
|------------|-------|----------------|------|--------|
| Exp1 | base | language_specific |  0.6090  | ✅ Complete |
| Exp1 | large | language_specific | - | 🔄 Running |
| Exp1 | base | multilingual_shuffled | - | 🔄 Running |
| Exp3 | base | language_specific |  0.4844  | ✅ Complete |

---

## Domain-Specific Results

*To be populated as experiments complete*

---

## Model Comparison Summary

*To be populated as experiments complete*

---

## Notes

1. **Data Split**: 80% training / 20% test (validation)
2. **Evaluation Metric**: RMSE (Root Mean Squared Error) - lower is better
3. **Early Stopping**: Used in all fine-tuning experiments (patience=5)
4. **Batch Size**: 1 (with gradient_accumulation_steps=8)
5. **Memory Optimization**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

---

**Generated**: 2026-01-22  
**Status**: Experiments in progress  
**Next Update**: As experiments complete
