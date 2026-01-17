#!/bin/bash
# Monitor Large Model Experiments Progress

cd "$(dirname "$0")"
source venv/bin/activate

echo "=========================================="
echo "Large Model Experiments Monitoring"
echo "=========================================="
echo "Time: $(date)"
echo ""

# Check processes
EXP1_PROCESS=$(ps aux | grep "run_all_experiments.*experiments 1.*large" | grep -v grep)
EXP3_PROCESS=$(ps aux | grep "run_all_experiments.*experiments 3.*large" | grep -v grep)

if [ -n "$EXP1_PROCESS" ]; then
    echo " Experiment 1 (Large) is running"
    echo "$EXP1_PROCESS" | awk '{print "  PID:", $2, "| CPU:", $3"%", "| Memory:", $4"%"}'
else
    echo "Error: Experiment 1 (Large) process not found"
fi

if [ -n "$EXP3_PROCESS" ]; then
    echo " Experiment 3 (Large) is running"
    echo "$EXP3_PROCESS" | awk '{print "  PID:", $2, "| CPU:", $3"%", "| Memory:", $4"%"}'
else
    echo "Error: Experiment 3 (Large) process not found"
fi

echo ""
echo " Experiment 1 (Large) Progress:"
for lang in eng rus ukr; do
    exp_dir="experiments/exp1_direct_finetune/${lang}_restaurant"
    if [ -d "$exp_dir" ]; then
        result_count=$(find "$exp_dir" -name "*_results_*.json" -type f 2>/dev/null | grep -v regenerate | wc -l)
        model_count=$(find "$exp_dir" -name "*.pth" -type f 2>/dev/null | wc -l)
        if [ "$result_count" -gt 0 ]; then
            latest_result=$(find "$exp_dir/results" -name "*_results_*.json" -type f 2>/dev/null | grep -v regenerate | head -1)
            if [ -n "$latest_result" ]; then
                rmse=$(python3 -c "import json; d=json.load(open('$latest_result')); print(d.get('best_rmse', d.get('final_best_rmse', 'N/A')))" 2>/dev/null | grep -v "inference only" | head -1)
                echo "  $lang: RMSE=$rmse (Results=$result_count, Models=$model_count)"
            fi
        else
            echo "  $lang: Pending (Results=$result_count, Models=$model_count)"
        fi
    fi
done

echo ""
echo " Experiment 3 (Large) Progress:"
for lang in eng rus ukr; do
    exp_dir="experiments/exp3_va_finetuned/${lang}_restaurant"
    if [ -d "$exp_dir" ]; then
        result_count=$(find "$exp_dir" -name "*_results_*.json" -type f 2>/dev/null | wc -l)
        model_count=$(find "$exp_dir" -name "*.pth" -type f 2>/dev/null | wc -l)
        if [ "$result_count" -gt 0 ]; then
            latest_result=$(find "$exp_dir/results" -name "*_results_*.json" -type f 2>/dev/null | head -1)
            if [ -n "$latest_result" ]; then
                rmse=$(python3 -c "import json; d=json.load(open('$latest_result')); print(d.get('best_rmse', d.get('final_best_rmse', 'N/A')))" 2>/dev/null | grep -v "inference only" | head -1)
                echo "  $lang: RMSE=$rmse (Results=$result_count, Models=$model_count)"
            fi
        else
            echo "  $lang: Pending (Results=$result_count, Models=$model_count)"
        fi
    fi
done

echo ""
echo "GPU 3 Status:"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | grep "^3," | awk -F', ' '{printf "  Memory: %s used, %s free | Utilization: %s\n", $2, $3, $4}'

echo ""
echo " Latest Logs:"
LATEST_EXP1=$(ls -t exp1_large_*.log 2>/dev/null | head -1)
LATEST_EXP3=$(ls -t exp3_large_*.log 2>/dev/null | head -1)

if [ -n "$LATEST_EXP1" ]; then
    echo "  Exp 1: $LATEST_EXP1"
    tail -3 "$LATEST_EXP1" 2>/dev/null | sed 's/^/    /'
fi

if [ -n "$LATEST_EXP3" ]; then
    echo "  Exp 3: $LATEST_EXP3"
    tail -3 "$LATEST_EXP3" 2>/dev/null | sed 's/^/    /'
fi

echo ""
echo "=========================================="
echo " Estimated Time Remaining:"
echo "  - Per language: ~20-30 minutes"
echo "  - Total (6 experiments): ~2-3 hours"
echo "=========================================="
