# Model Selection Notes

**Last Updated**: 2026-01-22

## Models Used in Experiments

### Active Models
- **xlm-roberta-base** (`FacebookAI/xlm-roberta-base`)
- **xlm-roberta-large** (`FacebookAI/xlm-roberta-large`)

## Excluded Models

The following models are **NOT** used in the experiments:

### 1. XLM-RoBERTa-XL (`facebook/xlm-roberta-xl`)
- **Reason**: Model too large for available GPU memory (40GB)
- **Status**: Excluded from all experiments
- **Note**: Even with aggressive memory optimizations (batch_size=1, gradient checkpointing, bfloat16), the model fails with Out of Memory (OOM) errors

### 2. mDeBERTa-v3-base (`microsoft/mdeberta-v3-base`)
- **Reason**: Persistent tokenizer/model file corruption issues
- **Status**: Excluded from all experiments
- **Note**: Despite multiple attempts to fix corrupted `spm.model` file, the issue persists (likely server-side corruption on HuggingFace)

## Configuration

All experiments use:
- **Precision**: bfloat16
- **Batch Size**: 4
- **Epochs**: 10
- **Early Stopping Patience**: 5

## GPU Selection

The experiment runner automatically selects **FREE GPUs only**:
- **Criteria**: Utilization < 10% AND Free Memory > 10GB
- **Selection**: Among free GPUs, chooses the one with most free memory
- **Fallback**: If no free GPUs, uses GPU with most free memory

---

**Note**: This document reflects the current experimental setup. Models may be added or removed based on resource availability and experimental requirements.
