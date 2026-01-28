# Comprehensive Results - Domain-Wise Analysis

**Status**: ✅ COMPLETE
**Last Updated**: 2026-01-27 22:03:20
**Configuration**: bfloat16, batch_size=4, epochs=10, early_stopping_patience=5

**Models Used**: Only **base** and **large** XLM-RoBERTa models are used in experiments.
**Excluded Models**: XL and mdeberta models are excluded.

This document provides comprehensive results for all experiments with domain-wise breakdown.

---

## Experiment 1: Direct Fine-tuning (No Pretraining)

### Finance Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | jpn | 0.6078 | 0.7451 | 0.5265 | 10 | ✅ COMPLETE |
| xlm-Roberta-base | zho | 0.3299 | 0.4322 | 0.2854 | 1 | ✅ COMPLETE |
| xlm-Roberta-large | jpn | 0.7113 | 0.9487 | 0.6571 | 10 | ✅ COMPLETE |
| xlm-Roberta-large | zho | 0.5564 | 0.6119 | 0.3512 | 6 | ✅ COMPLETE |

### Hotel Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | jpn | 0.4770 | 0.5594 | 0.4020 | 8 | ✅ COMPLETE |
| xlm-Roberta-large | jpn | 0.5705 | 0.5278 | 0.3967 | 2 | ✅ COMPLETE |

### Laptop Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | eng | 0.8693 | 0.9426 | 0.7313 | 1 | ✅ COMPLETE |
| xlm-Roberta-base | zho | 0.6084 | 0.6945 | 0.4846 | 5 | ✅ COMPLETE |
| xlm-Roberta-large | eng | 0.8014 | 0.8989 | 0.9216 | 2 | ✅ COMPLETE |
| xlm-Roberta-large | zho | 0.9677 | 1.0840 | 0.6311 | 5 | ✅ COMPLETE |

### Restaurant Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | eng | 0.8123 | 0.9420 | 0.8281 | 4 | ✅ COMPLETE |
| xlm-Roberta-base | rus | 0.8399 | 1.0535 | 1.0077 | 7 | ✅ COMPLETE |
| xlm-Roberta-base | ukr | 1.0074 | 1.2565 | 1.0198 | 8 | ✅ COMPLETE |
| xlm-Roberta-base | tat | 1.2861 | 1.5614 | 1.0605 | 4 | ✅ COMPLETE |
| xlm-Roberta-base | zho | 0.4736 | 0.4505 | 0.4294 | 7 | ✅ COMPLETE |
| xlm-Roberta-large | eng | 0.8804 | 1.0424 | 0.8463 | 1 | ✅ COMPLETE |
| xlm-Roberta-large | rus | 0.9044 | 1.0913 | 1.0420 | 3 | ✅ COMPLETE |
| xlm-Roberta-large | ukr | 0.9318 | 1.2567 | 1.0213 | 8 | ✅ COMPLETE |
| xlm-Roberta-large | tat | 1.3905 | 1.7936 | 1.2649 | 1 | ✅ COMPLETE |
| xlm-Roberta-large | zho | 0.9057 | 1.0503 | 0.6426 | 7 | ✅ COMPLETE |

---

## Experiment 2: VA-xlm-Roberta (Pretrained, Inference Only)

### Finance Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| inference xlm-Roberta-base | jpn | 0.5887 | 0.6864 | 0.4911 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-base | zho | 0.4681 | 0.5805 | 0.3557 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | jpn | 1.1337 | 1.3422 | 0.9251 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | zho | 0.7590 | 0.6924 | 0.8257 | N/A | ✅ COMPLETE |

### Hotel Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| inference xlm-Roberta-base | jpn | 0.4589 | 0.5203 | 0.3976 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | jpn | 0.9846 | 1.3732 | 0.5960 | N/A | ✅ COMPLETE |

### Laptop Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| inference xlm-Roberta-base | eng | 0.7751 | 0.8260 | 0.7242 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-base | zho | 0.6058 | 0.6912 | 0.5204 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | eng | 1.5050 | 1.8326 | 1.1773 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | zho | 0.9943 | 1.1754 | 0.8133 | N/A | ✅ COMPLETE |

### Restaurant Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| inference xlm-Roberta-base | eng | 0.8841 | 0.9198 | 0.8484 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-base | rus | 1.0062 | 1.0838 | 0.9286 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-base | ukr | 1.0685 | 1.1812 | 0.9559 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-base | tat | 1.2505 | 1.4747 | 1.0263 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-base | zho | 0.4707 | 0.4768 | 0.4645 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | eng | 1.6362 | 1.9165 | 1.3560 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | rus | 1.7305 | 2.0789 | 1.3821 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | ukr | 1.7305 | 2.0789 | 1.3821 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | tat | 1.7305 | 2.0789 | 1.3821 | N/A | ✅ COMPLETE |
| inference xlm-Roberta-large | zho | 0.8802 | 1.0270 | 0.7333 | N/A | ✅ COMPLETE |

---

## Experiment 3: VA-xlm-Roberta + Fine-tuning (Pretraining + Fine-tuning)

### Finance Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | jpn | 0.3807 | 0.4530 | 0.3696 | 3 | ✅ COMPLETE |
| xlm-Roberta-base | zho | 0.3428 | 0.4631 | 0.3310 | 7 | ✅ COMPLETE |
| xlm-Roberta-large | jpn | 0.8761 | 1.2767 | 0.4941 | 2 | ✅ COMPLETE |
| xlm-Roberta-large | zho | 0.5557 | 0.7821 | 0.3916 | 8 | ✅ COMPLETE |

### Hotel Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | jpn | 0.3867 | 0.4954 | 0.4296 | 6 | ✅ COMPLETE |
| xlm-Roberta-large | jpn | 0.8647 | 1.1125 | 0.6340 | 7 | ✅ COMPLETE |

### Laptop Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | eng | 0.5755 | 0.8195 | 0.7142 | 1 | ✅ COMPLETE |
| xlm-Roberta-base | zho | 0.6166 | 0.7691 | 0.6109 | 5 | ✅ COMPLETE |
| xlm-Roberta-large | eng | 1.3741 | 1.7512 | 1.0165 | 10 | ✅ COMPLETE |
| xlm-Roberta-large | zho | 0.9665 | 1.2349 | 0.7283 | 3 | ✅ COMPLETE |

### Restaurant Domain

| Model | Language | RMSE | Valence RMSE | Arousal RMSE | Best Epoch | Status |
|-------|----------|------|--------------|--------------|------------|--------|
| xlm-Roberta-base | eng | 0.5854 | 1.0138 | 0.8105 | 3 | ✅ COMPLETE |
| xlm-Roberta-base | rus | 0.4699 | 1.0552 | 1.0703 | 2 | ✅ COMPLETE |
| xlm-Roberta-base | ukr | 0.5191 | 1.3225 | 1.1713 | 5 | ✅ COMPLETE |
| xlm-Roberta-base | tat | 0.9173 | 1.0182 | 0.8171 | 2 | ✅ COMPLETE |
| xlm-Roberta-base | zho | 0.4316 | 0.4364 | 0.4640 | 6 | ✅ COMPLETE |
| xlm-Roberta-large | eng | 1.3028 | 1.8356 | 1.1247 | 3 | ✅ COMPLETE |
| xlm-Roberta-large | rus | 1.4270 | 1.8053 | 1.1782 | 1 | ✅ COMPLETE |
| xlm-Roberta-large | ukr | 1.4271 | 1.8053 | 1.1782 | 1 | ✅ COMPLETE |
| xlm-Roberta-large | tat | 1.4271 | 1.9056 | 0.9485 | 1 | ✅ COMPLETE |
| xlm-Roberta-large | zho | 0.9036 | 1.2123 | 0.6576 | 7 | ✅ COMPLETE |

---
