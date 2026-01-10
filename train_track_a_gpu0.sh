#!/bin/bash

# Training script for SemEval-2026 Task 3 Track A (DimABSA)
# Uses GPU 0 (CUDA_VISIBLE_DEVICES=0)
# Runs in background with logging

# Set GPU
export CUDA_VISIBLE_DEVICES=0

# Base paths
BASE_DIR="/home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026"
STARTER_KIT_DIR="${BASE_DIR}/starter_kit/task2task3/pipeline-based method"
cd "${STARTER_KIT_DIR}"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Log file
LOG_FILE="${STARTER_KIT_DIR}/log/training_track_a_$(date +%Y%m%d_%H%M%S).log"

echo "==========================================" | tee -a "${LOG_FILE}"
echo "Starting Track A Training on GPU 0" | tee -a "${LOG_FILE}"
echo "Timestamp: $(date)" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# Function to train a model
train_model() {
    local TASK=$1
    local DOMAIN=$2
    local LANGUAGE=$3
    local TRAIN_FILE=$4
    local DEV_FILE=$5
    
    echo "" | tee -a "${LOG_FILE}"
    echo "==========================================" | tee -a "${LOG_FILE}"
    echo "Training: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE}" | tee -a "${LOG_FILE}"
    echo "Train: ${TRAIN_FILE}, Dev: ${DEV_FILE}" | tee -a "${LOG_FILE}"
    echo "Timestamp: $(date)" | tee -a "${LOG_FILE}"
    echo "==========================================" | tee -a "${LOG_FILE}"
    
    python run_task2\&3_trainer_multilingual.py \
        --task ${TASK} \
        --domain ${DOMAIN} \
        --language ${LANGUAGE} \
        --data_path ./data/ \
        --log_path ./log/ \
        --save_model_path ./model/ \
        --output_path ./tasks/ \
        --model_name "hierarchical_va_${DOMAIN}_${LANGUAGE}" \
        --train_data ${TRAIN_FILE} \
        --infer_data ${DEV_FILE} \
        --bert_model_type bert-base-multilingual-uncased \
        --mode train \
        --epoch_num 5 \
        --batch_size 8 \
        --learning_rate 1e-3 \
        --tuning_bert_rate 2e-5 \
        --warm_up 0.1 \
        --beta 1.0 \
        --inference_beta 0.85 \
        --gpu True \
        --reload False \
        --hidden_size 768 \
        2>&1 | tee -a "${LOG_FILE}"
    
    local EXIT_CODE=${PIPESTATUS[0]}
    if [ ${EXIT_CODE} -eq 0 ]; then
        echo "✓ Completed: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE}" | tee -a "${LOG_FILE}"
    else
        echo "✗ Failed: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE} (Exit code: ${EXIT_CODE})" | tee -a "${LOG_FILE}"
    fi
    echo "" | tee -a "${LOG_FILE}"
    return ${EXIT_CODE}
}

# Train models for Task 3 (which also generates Task 2 outputs)
echo "Starting training for Track A - Task 3..." | tee -a "${LOG_FILE}"

# English Restaurant
train_model 3 res eng eng_restaurant_train_alltasks.jsonl eng_restaurant_dev_task3.jsonl

# English Laptop
train_model 3 lap eng eng_laptop_train_alltasks.jsonl eng_laptop_dev_task3.jsonl

# Chinese Restaurant
train_model 3 res zho zho_restaurant_train_alltasks.jsonl zho_restaurant_dev_task3.jsonl

# Chinese Laptop
train_model 3 lap zho zho_laptop_train_alltasks.jsonl zho_laptop_dev_task3.jsonl

# Japanese Hotel
train_model 3 hot jpn jpn_hotel_train_alltasks.jsonl jpn_hotel_dev_task3.jsonl

echo "" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
echo "All Track A training completed!" | tee -a "${LOG_FILE}"
echo "Final Timestamp: $(date)" | tee -a "${LOG_FILE}"
echo "Log file: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
