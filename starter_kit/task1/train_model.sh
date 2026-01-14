#!/bin/bash
# Training script that runs pretraining and fine-tuning with separate result files

set -e  # Exit on error

echo "=========================================="
echo "Starting Model Training Pipeline"
echo "=========================================="
echo ""

# Configuration
DATA_DIR="./data/train_80"
TEST_DATA_DIR="./data/test_20"
PRETRAIN_OUTPUT="./pretraining/models"
FINETUNE_OUTPUT="./finetuning/models"
LANGUAGES="eng jpn rus ukr"
FINETUNE_LANG="eng"
DOMAINS="restaurant laptop"
MODEL_NAME="xlm-roberta-base"

# Step 1: Pretraining
echo "=========================================="
echo "STEP 1: Multilingual Pretraining"
echo "=========================================="
echo "Languages: $LANGUAGES"
echo "Output: $PRETRAIN_OUTPUT"
echo ""

python3 pretraining/pretrain.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$PRETRAIN_OUTPUT" \
    --languages $LANGUAGES \
    --domains restaurant \
    --model_name "$MODEL_NAME"

echo ""
echo "✅ Pretraining completed!"
echo ""

# Step 2: Fine-tuning
echo "=========================================="
echo "STEP 2: Fine-tuning on English"
echo "=========================================="
echo "Language: $FINETUNE_LANG"
echo "Domains: $DOMAINS"
echo "Output: $FINETUNE_OUTPUT"
echo ""

python3 finetuning/finetune.py \
    --pretrained_model_dir "$PRETRAIN_OUTPUT" \
    --data_dir "$DATA_DIR" \
    --test_data_dir "$TEST_DATA_DIR" \
    --output_dir "$FINETUNE_OUTPUT" \
    --lang "$FINETUNE_LANG" \
    --domains $DOMAINS \
    --model_name "$MODEL_NAME"

echo ""
echo "=========================================="
echo "✅ Training Pipeline Completed!"
echo "=========================================="
echo ""
echo "Results saved in separate files:"
echo "  - Pretraining: $PRETRAIN_OUTPUT/results/"
echo "  - Fine-tuning: $FINETUNE_OUTPUT/results/"
echo ""
