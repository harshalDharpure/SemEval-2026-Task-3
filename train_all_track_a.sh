#!/bin/bash

# Training script for SemEval-2026 Task 3 Track A (DimABSA)
# This script trains models for all language-domain combinations in Track A

# Base paths
BASE_DIR="/home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026"
DATA_DIR="${BASE_DIR}/task-dataset/track_a"
STARTER_KIT_DIR="${BASE_DIR}/starter_kit/task2task3/pipeline-based method"
BERT_MODEL="bert-base-multilingual-uncased"

# Create necessary directories
mkdir -p ${STARTER_KIT_DIR}/data
mkdir -p ${STARTER_KIT_DIR}/model
mkdir -p ${STARTER_KIT_DIR}/log
mkdir -p ${STARTER_KIT_DIR}/tasks/subtask_2
mkdir -p ${STARTER_KIT_DIR}/tasks/subtask_3

# Function to train a model
train_model() {
    local TASK=$1
    local DOMAIN=$2
    local LANGUAGE=$3
    local TRAIN_FILE=$4
    local DEV_FILE=$5
    
    echo "=========================================="
    echo "Training: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE}"
    echo "=========================================="
    
    cd ${STARTER_KIT_DIR}
    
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
        --bert_model_type ${BERT_MODEL} \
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
        --hidden_size 768
    
    echo "Completed: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE}"
    echo ""
}

# Copy data files to data directory
echo "Copying data files..."
cp ${DATA_DIR}/subtask_3/eng/eng_restaurant_train_alltasks.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/eng/eng_restaurant_dev_task3.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/eng/eng_laptop_train_alltasks.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/eng/eng_laptop_dev_task3.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/zho/zho_restaurant_train_alltasks.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/zho/zho_restaurant_dev_task3.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/zho/zho_laptop_train_alltasks.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/zho/zho_laptop_dev_task3.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/jpn/jpn_hotel_train_alltasks.jsonl ${STARTER_KIT_DIR}/data/
cp ${DATA_DIR}/subtask_3/jpn/jpn_hotel_dev_task3.jsonl ${STARTER_KIT_DIR}/data/

# Train models for Task 3 (which also generates Task 2 outputs)
echo "Starting training for Task 3..."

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

echo "All training completed!"
