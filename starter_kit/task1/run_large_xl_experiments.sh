#!/bin/bash
# Script to run Large and XL model experiments in parallel
# This script will run experiments on different GPUs

cd "$(dirname "$0")"

echo "=========================================="
echo "Starting Large and XL Model Experiments"
echo "=========================================="
echo ""

# Check GPU availability
echo "Checking GPU availability..."
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader,nounits | head -5
echo ""

# Create logs directory
mkdir -p experiments/logs

# Function to run experiment and log output
run_exp() {
    local exp=$1
    local model=$2
    local gpu=$3
    local log_file="experiments/logs/exp${exp}_${model}_gpu${gpu}.log"
    
    echo "Starting Exp${exp} ${model} on GPU ${gpu}..."
    echo "Log file: ${log_file}"
    
    CUDA_VISIBLE_DEVICES=${gpu} python3 run_experiments.py \
        --experiment ${exp} \
        --model_size ${model} \
        --data_structure language_specific \
        --languages eng rus ukr jpn tat zho \
        --gpu ${gpu} \
        > ${log_file} 2>&1 &
    
    echo "Started with PID: $!"
    echo ""
}

# Run experiments in parallel on different GPUs
echo "Starting experiments..."
echo ""

# Exp1 - Large model on GPU 0
run_exp 1 large 0

# Exp3 - Large model on GPU 1 (includes pretraining)
run_exp 3 large 1

# Exp1 - XL model on GPU 2
run_exp 1 xl 2

# Exp3 - XL model on GPU 3 (includes pretraining)
run_exp 3 xl 3

echo "=========================================="
echo "All experiments started!"
echo "=========================================="
echo ""
echo "Monitor progress with:"
echo "  tail -f experiments/logs/exp*_large_gpu*.log"
echo "  tail -f experiments/logs/exp*_xl_gpu*.log"
echo ""
echo "Check GPU usage:"
echo "  watch -n 5 nvidia-smi"
echo ""
echo "Check running processes:"
echo "  ps aux | grep run_experiments"
