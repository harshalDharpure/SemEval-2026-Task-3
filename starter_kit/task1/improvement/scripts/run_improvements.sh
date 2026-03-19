#!/bin/bash
# Run all improvement experiments

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMPROVEMENT_DIR="$(dirname "$SCRIPT_DIR")"
BASE_DIR="$(dirname "$IMPROVEMENT_DIR")"

CONFIG_FILE="$IMPROVEMENT_DIR/configs/hyperparameters.json"
DATA_DIR="$BASE_DIR/../task-dataset/track_a/subtask_1"

# Languages and domains
LANGUAGES=("eng" "rus" "ukr")
DOMAIN="restaurant"

echo "============================================================"
echo "Running Improvement Experiments"
echo "============================================================"

# 1. Train improved base model
echo ""
echo "1. Training Improved Base Model..."
echo "============================================================"
for lang in "${LANGUAGES[@]}"; do
    echo "Training $lang..."
    OUTPUT_DIR="$IMPROVEMENT_DIR/experiments/improved_base_${lang}_${DOMAIN}"
    python3 "$SCRIPT_DIR/train_improved.py" \
        --config "$CONFIG_FILE" \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --lang "$lang" \
        --domain "$DOMAIN" \
        --pretrained_model "$BASE_DIR/pretraining/models/va_roberta_multilingual_best.pth" \
        2>&1 | tee "$OUTPUT_DIR/training.log"
done

# 2. Train improved large model
echo ""
echo "2. Training Improved Large Model..."
echo "============================================================"
for lang in "${LANGUAGES[@]}"; do
    echo "Training $lang with large model..."
    OUTPUT_DIR="$IMPROVEMENT_DIR/experiments/improved_large_${lang}_${DOMAIN}"
    # Use large config
    python3 "$SCRIPT_DIR/train_improved.py" \
        --config "$CONFIG_FILE" \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --lang "$lang" \
        --domain "$DOMAIN" \
        --pretrained_model "$BASE_DIR/pretraining/models/va_roberta_multilingual_best.pth" \
        2>&1 | tee "$OUTPUT_DIR/training.log"
done

echo ""
echo "============================================================"
echo "Training completed!"
echo "============================================================"
