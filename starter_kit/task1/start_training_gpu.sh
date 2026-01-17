#!/bin/bash
# Start training on GPU in background

cd "$(dirname "$0")"

# Activate virtual environment
source venv/bin/activate

# Set GPU device (use GPU 0)
export CUDA_VISIBLE_DEVICES=0

# Create directories
mkdir -p pretraining/models/results
mkdir -p finetuning/models/results

echo "=========================================="
echo "Starting Training on GPU"
echo "=========================================="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Start time: $(date)"
echo ""

# Step 1: Pretraining (in background)
echo "Starting pretraining in background..."
nohup python pretraining/pretrain.py \
    --data_dir data/train_80 \
    --output_dir pretraining/models \
    --languages eng rus ukr \
    --domains restaurant \
    --model_name xlm-roberta-base \
    > pretraining_$(date +%Y%m%d_%H%M%S).log 2>&1 &

PRETRAIN_PID=$!
echo "Pretraining started with PID: $PRETRAIN_PID"
echo "Log file: pretraining_$(date +%Y%m%d_%H%M%S).log"
echo ""

# Wait for pretraining to complete
echo "Waiting for pretraining to complete..."
wait $PRETRAIN_PID
PRETRAIN_EXIT=$?

if [ $PRETRAIN_EXIT -eq 0 ]; then
    echo " Pretraining completed successfully!"
    echo ""
    
    # Step 2: Fine-tuning (in background)
    echo "Starting fine-tuning in background..."
    nohup python finetuning/finetune.py \
        --pretrained_model_dir pretraining/models \
        --data_dir data/train_80 \
        --test_data_dir data/test_20 \
        --output_dir finetuning/models \
        --lang eng \
        --domains restaurant laptop \
        --model_name xlm-roberta-base \
        > finetuning_$(date +%Y%m%d_%H%M%S).log 2>&1 &
    
    FINETUNE_PID=$!
    echo "Fine-tuning started with PID: $FINETUNE_PID"
    echo "Log file: finetuning_$(date +%Y%m%d_%H%M%S).log"
    echo ""
    echo "Training is running in background!"
    echo "Check progress with: tail -f finetuning_*.log"
    echo "Check GPU usage: watch -n 1 nvidia-smi"
    echo ""
    
    # Don't wait - let it run in background
    echo "Background process started. Training will continue..."
    echo "To check status: ps aux | grep finetune"
    echo "To stop: kill $FINETUNE_PID"
else
    echo "Error: Pretraining failed with exit code: $PRETRAIN_EXIT"
    exit 1
fi
