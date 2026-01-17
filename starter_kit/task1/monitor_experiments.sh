#!/bin/bash
# Real-time monitoring of experiments

cd "$(dirname "$0")"

echo "=========================================="
echo "Experiment Monitoring Dashboard"
echo "=========================================="
echo "Time: $(date)"
echo ""

# Check running processes
echo " Running Processes:"
RUNNING=$(ps aux | grep -E "(run_all_experiments|pretrain|finetune)" | grep -v grep | wc -l)
if [ $RUNNING -gt 0 ]; then
    echo "   $RUNNING experiment process(es) running"
    ps aux | grep -E "(run_all_experiments|pretrain|finetune)" | grep -v grep | awk '{print "    PID:", $2, "|", $11, $12, $13, $14}'
else
    echo "  Warning:  No experiments running"
fi
echo ""

# GPU Status
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader | head -1 | awk -F', ' '{printf "  GPU %s: %s | Usage: %s | Memory: %s/%s | Temp: %s°C\n", $1, $2, $3, $4, $5, $6}'
echo ""

# Experiment Progress
echo " Experiment Progress:"
if [ -d "experiments" ]; then
    for exp in exp1_direct_finetune exp2_va_pretrained exp3_va_finetuned; do
        exp_dir="experiments/$exp"
        if [ -d "$exp_dir" ]; then
            lang_dirs=$(find "$exp_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
            result_files=$(find "$exp_dir" -name "*.json" -o -name "*.csv" 2>/dev/null | wc -l)
            echo "  $exp:"
            echo "    - Language/domain combinations: $lang_dirs"
            echo "    - Result files: $result_files"
            
            # Check for completed experiments
            for lang_dir in "$exp_dir"/*/; do
                if [ -d "$lang_dir" ]; then
                    lang_name=$(basename "$lang_dir")
                    results_dir="$lang_dir/results"
                    if [ -d "$results_dir" ]; then
                        json_count=$(find "$results_dir" -name "*_results_*.json" 2>/dev/null | wc -l)
                        if [ $json_count -gt 0 ]; then
                            latest_json=$(find "$results_dir" -name "*_results_*.json" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
                            if [ -n "$latest_json" ]; then
                                # Check if training completed
                                if grep -q "training_completed" "$latest_json" 2>/dev/null; then
                                    echo "       $lang_name: Completed"
                                else
                                    echo "      IN PROGRESS $lang_name: In progress"
                                fi
                            fi
                        fi
                    fi
                fi
            done
        fi
    done
else
    echo "  Experiments directory not created yet"
fi
echo ""

# Latest Results
echo " Latest Results:"
LATEST_RESULTS=$(find experiments -name "*_results_*.json" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
if [ -n "$LATEST_RESULTS" ]; then
    echo "  Latest: $(basename $LATEST_RESULTS)"
    # Extract key metrics
    if command -v python3 &> /dev/null; then
        python3 << EOF
import json
import sys
try:
    with open('$LATEST_RESULTS', 'r') as f:
        data = json.load(f)
    print(f"    Model: {data.get('config', {}).get('model_name', 'N/A')}")
    print(f"    Language: {data.get('config', {}).get('language', 'N/A')}")
    print(f"    Domain: {data.get('config', {}).get('domain', 'N/A')}")
    print(f"    Best RMSE: {data.get('best_rmse', data.get('final_best_rmse', 'N/A'))}")
    print(f"    Epochs: {data.get('total_epochs_trained', len(data.get('epochs_data', [])))}")
    if data.get('training_completed'):
        print(f"    Status:  Completed")
    else:
        print(f"    Status: IN PROGRESS In progress")
except Exception as e:
    print(f"    Error reading: {e}")
EOF
    fi
else
    echo "  No results files found yet"
fi
echo ""

# Log Status
echo " Log Files:"
LATEST_LOG=$(ls -t experiments_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "  Latest: $LATEST_LOG"
    echo "  Size: $(du -h "$LATEST_LOG" | cut -f1)"
    echo "  Last 3 lines:"
    tail -3 "$LATEST_LOG" 2>/dev/null | sed 's/^/    /'
else
    echo "  No log files found"
fi
echo ""

# Results Table Status
echo " Results Table:"
if [ -f "experiments/experiment_results.csv" ]; then
    ROW_COUNT=$(wc -l < experiments/experiment_results.csv)
    echo "   experiment_results.csv exists ($((ROW_COUNT-1)) experiments)"
    echo "  Preview:"
    head -5 experiments/experiment_results.csv | column -t -s',' 2>/dev/null | sed 's/^/    /' || head -3 experiments/experiment_results.csv | sed 's/^/    /'
else
    echo "  IN PROGRESS Will be created after all experiments complete"
fi
echo ""

# Best Models Status
echo " Best Models:"
if [ -f "experiments/submission/best_models.json" ]; then
    echo "   Best models selected"
    echo "  Preview:"
    head -15 experiments/submission/best_models.json | sed 's/^/    /'
else
    echo "  IN PROGRESS Will be selected after all experiments complete"
fi
echo ""

echo "=========================================="
echo " Tips:"
echo "  - Monitor continuously: watch -n 10 bash monitor_experiments.sh"
echo "  - View live log: tail -f experiments_*.log"
echo "  - Check GPU: watch -n 1 nvidia-smi"
echo "=========================================="
