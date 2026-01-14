#!/bin/bash
# Run all experiments on GPU in background

set -e

cd "$(dirname "$0")"

# Activate virtual environment
source venv/bin/activate

# Set GPU device
export CUDA_VISIBLE_DEVICES=0

echo "=========================================="
echo "Running All Experiments on GPU"
echo "=========================================="
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Start time: $(date)"
echo ""

# Run all experiments in background
nohup python3 run_all_experiments.py \
    --experiments all \
    --languages eng rus ukr \
    --domains restaurant \
    > experiments_$(date +%Y%m%d_%H%M%S).log 2>&1 &

EXPERIMENTS_PID=$!
echo "Experiments started with PID: $EXPERIMENTS_PID"
echo ""
echo "Monitor progress:"
echo "  tail -f experiments_*.log"
echo "  watch -n 1 nvidia-smi"
echo ""
echo "Check status:"
echo "  ps aux | grep run_all_experiments"
echo ""
echo "Results will be saved to:"
echo "  - experiments/experiment_results.csv"
echo "  - experiments/submission/best_models.json"
echo ""
