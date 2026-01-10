#!/bin/bash

# Training script for English models only (Task A)
# Optimized for GPU memory constraints
# Uses reduced batch size and gradient accumulation

# Set GPU
export CUDA_VISIBLE_DEVICES=0

# Enable PyTorch memory optimization
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Base paths
BASE_DIR="/home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026"
STARTER_KIT_DIR="${BASE_DIR}/starter_kit/task2task3/pipeline-based method"
cd "${STARTER_KIT_DIR}"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Log file
LOG_FILE="${STARTER_KIT_DIR}/log/training_english_only_$(date +%Y%m%d_%H%M%S).log"

echo "==========================================" | tee -a "${LOG_FILE}"
echo "Starting English Models Training (Task A)" | tee -a "${LOG_FILE}"
echo "Timestamp: $(date)" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# Clear GPU cache before starting
echo "Clearing GPU cache..." | tee -a "${LOG_FILE}"
python -c "import torch; torch.cuda.empty_cache()" 2>&1 | tee -a "${LOG_FILE}"

# Check GPU status
echo "" | tee -a "${LOG_FILE}"
echo "GPU Status:" | tee -a "${LOG_FILE}"
nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu --format=csv,noheader 2>&1 | tee -a "${LOG_FILE}"
echo "" | tee -a "${LOG_FILE}"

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
    
    # Clear GPU cache before each training
    python -c "import torch; torch.cuda.empty_cache()" 2>&1 > /dev/null
    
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
        --batch_size 4 \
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
    
    # Clear GPU cache after each training
    python -c "import torch; torch.cuda.empty_cache()" 2>&1 > /dev/null
    
    if [ ${EXIT_CODE} -eq 0 ]; then
        echo "✓ Successfully completed: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE}" | tee -a "${LOG_FILE}"
    else
        echo "✗ Failed: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE} (Exit code: ${EXIT_CODE})" | tee -a "${LOG_FILE}"
        echo "Attempting with even smaller batch size (batch_size=2)..." | tee -a "${LOG_FILE}"
        
        # Retry with smaller batch size
        python -c "import torch; torch.cuda.empty_cache()" 2>&1 > /dev/null
        sleep 5
        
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
            --batch_size 2 \
            --learning_rate 1e-3 \
            --tuning_bert_rate 2e-5 \
            --warm_up 0.1 \
            --beta 1.0 \
            --inference_beta 0.85 \
            --gpu True \
            --reload False \
            --hidden_size 768 \
            2>&1 | tee -a "${LOG_FILE}"
        
        EXIT_CODE=${PIPESTATUS[0]}
        if [ ${EXIT_CODE} -eq 0 ]; then
            echo "✓ Successfully completed with batch_size=2: Task=${TASK}, Domain=${DOMAIN}, Language=${LANGUAGE}" | tee -a "${LOG_FILE}"
        else
            echo "✗ Still failed even with batch_size=2. Please check GPU memory." | tee -a "${LOG_FILE}"
        fi
    fi
    
    echo "" | tee -a "${LOG_FILE}"
    return ${EXIT_CODE}
}

# Train English models only for Task 3 (which also generates Task 2 outputs)
echo "Starting training for English models (Task A)..." | tee -a "${LOG_FILE}"

# English Restaurant
train_model 3 res eng eng_restaurant_train_alltasks.jsonl eng_restaurant_dev_task3.jsonl

# English Laptop
train_model 3 lap eng eng_laptop_train_alltasks.jsonl eng_laptop_dev_task3.jsonl

echo "" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
echo "English Models Training Completed!" | tee -a "${LOG_FILE}"
echo "Final Timestamp: $(date)" | tee -a "${LOG_FILE}"
echo "Log file: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# Check output files
echo "" | tee -a "${LOG_FILE}"
echo "Checking generated files..." | tee -a "${LOG_FILE}"
if [ -f "./tasks/subtask_2/pred_eng_restaurant.jsonl" ]; then
    echo "✓ Task 2 - English Restaurant: $(wc -l < ./tasks/subtask_2/pred_eng_restaurant.jsonl) lines" | tee -a "${LOG_FILE}"
else
    echo "✗ Task 2 - English Restaurant: NOT FOUND" | tee -a "${LOG_FILE}"
fi

if [ -f "./tasks/subtask_3/pred_eng_restaurant.jsonl" ]; then
    echo "✓ Task 3 - English Restaurant: $(wc -l < ./tasks/subtask_3/pred_eng_restaurant.jsonl) lines" | tee -a "${LOG_FILE}"
else
    echo "✗ Task 3 - English Restaurant: NOT FOUND" | tee -a "${LOG_FILE}"
fi

if [ -f "./tasks/subtask_2/pred_eng_laptop.jsonl" ]; then
    echo "✓ Task 2 - English Laptop: $(wc -l < ./tasks/subtask_2/pred_eng_laptop.jsonl) lines" | tee -a "${LOG_FILE}"
else
    echo "✗ Task 2 - English Laptop: NOT FOUND" | tee -a "${LOG_FILE}"
fi

if [ -f "./tasks/subtask_3/pred_eng_laptop.jsonl" ]; then
    echo "✓ Task 3 - English Laptop: $(wc -l < ./tasks/subtask_3/pred_eng_laptop.jsonl) lines" | tee -a "${LOG_FILE}"
else
    echo "✗ Task 3 - English Laptop: NOT FOUND" | tee -a "${LOG_FILE}"
fi

echo "" | tee -a "${LOG_FILE}"
