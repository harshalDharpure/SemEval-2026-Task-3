#!/bin/bash
# Generate predictions for all official test files

cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1

OFFICIAL_TEST_DIR="/DATA/vaneet_2221cs15/demo/DimABSA2026/task-dataset/track_a/subtask_1"
OUTPUT_DIR="submission_official/subtask_1"
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "Generating Predictions for Official Test Files"
echo "============================================================"

# Best models for restaurant domain
python3 generate_submission_predictions.py \
    --test_file "$OFFICIAL_TEST_DIR/eng/eng_restaurant_test_task1.jsonl" \
    --output_file "$OUTPUT_DIR/pred_eng_restaurant.jsonl" \
    --model_path "experiments/exp3_pretrain_finetune_base_language_specific_eng_finetune/va_roberta_eng_restaurant_best.pth" \
    --model_name "xlm-roberta-base" \
    --device "cuda" 2>&1 | grep -E "(Processing|Generated|Error|Warning)" || echo "✅ eng_restaurant done"

python3 generate_submission_predictions.py \
    --test_file "$OFFICIAL_TEST_DIR/rus/rus_restaurant_test_task1.jsonl" \
    --output_file "$OUTPUT_DIR/pred_rus_restaurant.jsonl" \
    --model_path "experiments/exp3_pretrain_finetune_base_language_specific_rus_finetune/va_roberta_rus_restaurant_best.pth" \
    --model_name "xlm-roberta-base" \
    --device "cuda" 2>&1 | grep -E "(Processing|Generated|Error|Warning)" || echo "✅ rus_restaurant done"

python3 generate_submission_predictions.py \
    --test_file "$OFFICIAL_TEST_DIR/ukr/ukr_restaurant_test_task1.jsonl" \
    --output_file "$OUTPUT_DIR/pred_ukr_restaurant.jsonl" \
    --model_path "experiments/exp3_pretrain_finetune_base_language_specific_ukr_finetune/va_roberta_ukr_restaurant_best.pth" \
    --model_name "xlm-roberta-base" \
    --device "cuda" 2>&1 | grep -E "(Processing|Generated|Error|Warning)" || echo "✅ ukr_restaurant done"

echo ""
echo "============================================================"
echo "Creating submission zip..."
echo "============================================================"

python3 create_submission_zip.py --submission_dir submission_official --output submission_official.zip

echo ""
echo "✅ Done! Submission file: submission_official.zip"
