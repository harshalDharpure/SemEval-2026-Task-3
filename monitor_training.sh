#!/bin/bash

# Quick monitoring script for English models training

echo "=========================================="
echo "English Models Training Monitor"
echo "=========================================="
echo ""

# Check if training process is running
PROCESS_COUNT=$(ps aux | grep "run_task2&3_trainer_multilingual.py" | grep -v grep | wc -l)
if [ $PROCESS_COUNT -gt 0 ]; then
    echo "✅ Training is RUNNING (Processes: $PROCESS_COUNT)"
else
    echo "❌ Training is NOT running"
fi

echo ""

# GPU Status
echo "GPU 0 Status:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free --format=csv,noheader | grep "^0," | awk -F',' '{printf "  Utilization: %s\n  Memory Used: %s / %s\n  Memory Free: %s\n", $3, $4, $5, $6}'

echo ""

# Find latest log file
LATEST_LOG=$(ls -t /home/vaneet_2221cs15/sent/sentiment/sentasab/DimABSA2026/starter_kit/task2task3/pipeline-based\ method/log/training_english_only_*.log 2>/dev/null | head -1)

if [ -n "$LATEST_LOG" ]; then
    echo "Latest Log File: $(basename $LATEST_LOG)"
    echo ""
    echo "Last 10 lines:"
    echo "----------------------------------------"
    tail -n 10 "$LATEST_LOG"
    echo "----------------------------------------"
else
    echo "No log file found yet"
fi

echo ""

# Check for output files
echo "Generated Files:"
echo "  Task 2 - Restaurant: $([ -f "./tasks/subtask_2/pred_eng_restaurant.jsonl" ] && echo "✅ $(wc -l < ./tasks/subtask_2/pred_eng_restaurant.jsonl) lines" || echo "❌ Not created yet")"
echo "  Task 3 - Restaurant: $([ -f "./tasks/subtask_3/pred_eng_restaurant.jsonl" ] && echo "✅ $(wc -l < ./tasks/subtask_3/pred_eng_restaurant.jsonl) lines" || echo "❌ Not created yet")"
echo "  Task 2 - Laptop:     $([ -f "./tasks/subtask_2/pred_eng_laptop.jsonl" ] && echo "✅ $(wc -l < ./tasks/subtask_2/pred_eng_laptop.jsonl) lines" || echo "❌ Not created yet")"
echo "  Task 3 - Laptop:     $([ -f "./tasks/subtask_3/pred_eng_laptop.jsonl" ] && echo "✅ $(wc -l < ./tasks/subtask_3/pred_eng_laptop.jsonl) lines" || echo "❌ Not created yet")"

echo ""

# Check model files
echo "Model Files:"
if [ -f "./model/task3_res_eng.pth" ]; then
    MODEL_SIZE=$(ls -lh ./model/task3_res_eng.pth | awk '{print $5}')
    echo "  Restaurant Model: ✅ $MODEL_SIZE"
else
    echo "  Restaurant Model: ❌ Not created yet"
fi

if [ -f "./model/task3_lap_eng.pth" ]; then
    MODEL_SIZE=$(ls -lh ./model/task3_lap_eng.pth | awk '{print $5}')
    echo "  Laptop Model:     ✅ $MODEL_SIZE"
else
    echo "  Laptop Model:     ❌ Not created yet"
fi

echo ""
echo "=========================================="
echo "To continuously monitor:"
echo "  watch -n 5 bash monitor_training.sh"
echo ""
echo "To view live logs:"
echo "  tail -f log/training_english_only_*.log"
echo "=========================================="
