#!/bin/bash
# Script to monitor experiments and update RMSE results periodically

cd /DATA/vaneet_2221cs15/demo/SemEval-2026-Task-3/starter_kit/task1

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages:$PYTHONPATH"

echo "Starting experiment monitor..."
echo "This script will update RMSE_RESULTS.md every 5 minutes"
echo "Press Ctrl+C to stop"

while true; do
    echo ""
    echo "=========================================="
    echo "$(date): Updating RMSE results..."
    python3 track_rmse_results.py
    
    echo "Checking experiment status..."
    ps aux | grep -E "run_experiments|pretrain|finetune" | grep -v grep | wc -l | xargs echo "Active processes:"
    
    sleep 300  # Wait 5 minutes
done
