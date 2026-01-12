#!/bin/bash

# Script to check training status

echo "=========================================="
echo "Training Status Check"
echo "=========================================="
echo ""

# Check if training process is running
echo "1. Process Status:"
ps aux | grep -E "(setup_and_train|train_track_a|run_task2)" | grep -v grep | head -5
echo ""

# Check GPU usage
echo "2. GPU Usage (GPU 0):"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader | grep "^0,"
echo ""

# Check log files
echo "3. Latest Log Entries:"
if [ -f "/tmp/track_a_setup_training.log" ]; then
    echo "--- Setup/Training Log (last 10 lines) ---"
    tail -10 /tmp/track_a_setup_training.log
else
    echo "No setup log found"
fi
echo ""

# Check training logs
TRAINING_LOG=$(ls -t /home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/starter_kit/task2task3/pipeline-based\ method/log/training_track_a_*.log 2>/dev/null | head -1)
if [ -n "$TRAINING_LOG" ]; then
    echo "4. Training Progress (last 15 lines):"
    tail -15 "$TRAINING_LOG"
else
    echo "4. No training log found yet"
fi
echo ""

# Check model files
echo "5. Saved Models:"
ls -lh /home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/starter_kit/task2task3/pipeline-based\ method/model/*.pth 2>/dev/null | tail -5 || echo "No models saved yet"
echo ""

# Check output files
echo "6. Prediction Files:"
ls -lh /home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/starter_kit/task2task3/pipeline-based\ method/tasks/subtask_*/pred_*.jsonl 2>/dev/null | tail -5 || echo "No predictions generated yet"
echo ""

echo "=========================================="
