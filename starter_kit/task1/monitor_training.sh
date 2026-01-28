#!/bin/bash
# Monitor training progress and update results table

cd "$(dirname "$0")"

echo "=========================================="
echo "Training Status Monitor"
echo "=========================================="
echo ""

# Check running processes
echo "Running Experiments:"
ps aux | grep "run_experiments.py" | grep -v grep | awk '{print "  PID:", $2, "| GPU:", $NF, "|", $11, $12, $13, $14, $15}'
echo ""

# Check GPU usage
echo "GPU Usage:"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader | awk -F',' '{printf "  GPU %s: %s used / %s total (%s%% util)\n", $1, $3, $4, $5}'
echo ""

# Check latest log files
echo "Latest Log Files:"
ls -lth experiments/logs/exp_all_*.log 2>/dev/null | head -5 | awk '{print "  " $9, "(" $6, $7, $8 ")"}'
echo ""

# Check experiment directories
echo "Experiment Directories:"
find experiments -maxdepth 1 -type d -name "exp*" | sort | head -10 | while read dir; do
    count=$(find "$dir" -name "*.pth" -o -name "pred_*.jsonl" 2>/dev/null | wc -l)
    echo "  $dir: $count files"
done
echo ""

# Check for completed experiments
echo "Checking for completed predictions..."
find experiments -name "pred_*.jsonl" -type f 2>/dev/null | wc -l | xargs -I {} echo "  Found {} prediction files"
echo ""

echo "=========================================="
echo "To view live logs:"
echo "  tail -f experiments/logs/exp_all_*.log"
echo "=========================================="
