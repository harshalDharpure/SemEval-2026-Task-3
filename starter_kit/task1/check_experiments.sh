#!/bin/bash
# Script to check experiment status and results

cd "$(dirname "$0")"

echo "=========================================="
echo "Experiment Status Check"
echo "=========================================="
echo ""

# Check if experiments are running
echo "1. Running Processes:"
ps aux | grep -E "(run_all_experiments|pretrain|finetune)" | grep -v grep | head -5
echo ""

# Check GPU usage
echo "2. GPU Usage:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader | head -1
echo ""

# Check experiment directories
echo "3. Experiment Directories:"
if [ -d "experiments" ]; then
    for exp_dir in experiments/exp*; do
        if [ -d "$exp_dir" ]; then
            exp_name=$(basename "$exp_dir")
            count=$(find "$exp_dir" -type f \( -name "*.json" -o -name "*.csv" -o -name "*.jsonl" \) 2>/dev/null | wc -l)
            echo "  $exp_name: $count result files"
        fi
    done
else
    echo "  Experiments directory not created yet"
fi
echo ""

# Check latest log
echo "4. Latest Log Entries:"
LATEST_LOG=$(ls -t experiments_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "  Log: $LATEST_LOG"
    tail -20 "$LATEST_LOG" 2>/dev/null | head -10
else
    echo "  No log file found"
fi
echo ""

# Check results table
echo "5. Results Table:"
if [ -f "experiments/experiment_results.csv" ]; then
    echo "   Results table exists"
    wc -l experiments/experiment_results.csv
else
    echo "  IN PROGRESS Results table not created yet (will be created after all experiments complete)"
fi
echo ""

# Check best models
echo "6. Best Models Selection:"
if [ -f "experiments/submission/best_models.json" ]; then
    echo "   Best models selected"
    cat experiments/submission/best_models.json | head -20
else
    echo "  IN PROGRESS Best models not selected yet (will be selected after all experiments complete)"
fi
echo ""

echo "=========================================="
