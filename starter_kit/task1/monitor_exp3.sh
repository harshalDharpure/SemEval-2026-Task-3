#!/bin/bash
# Monitor Experiment 3 progress

cd "$(dirname "$0")"
source venv/bin/activate

echo "=========================================="
echo "Experiment 3 Monitoring"
echo "=========================================="
echo "Time: $(date)"
echo ""

# Check process
PROCESS=$(ps aux | grep "run_all_experiments.*experiments 3" | grep -v grep)
if [ -n "$PROCESS" ]; then
    echo "✅ Experiment 3 process is running"
    echo "$PROCESS" | awk '{print "  PID:", $2, "| CPU:", $3"%", "| Memory:", $4"%"}'
else
    echo "❌ Experiment 3 process not found"
fi

echo ""
echo "📁 Experiment 3 Directories:"
for lang in eng rus ukr; do
    exp_dir="experiments/exp3_va_finetuned/${lang}_restaurant"
    if [ -d "$exp_dir" ]; then
        result_count=$(find "$exp_dir" -name "*_results_*.json" 2>/dev/null | wc -l)
        pred_count=$(find "$exp_dir" -name "predictions_*.jsonl" 2>/dev/null | wc -l)
        model_count=$(find "$exp_dir" -name "*.pth" 2>/dev/null | wc -l)
        echo "  $lang: Results=$result_count, Predictions=$pred_count, Models=$model_count"
    fi
done

echo ""
echo "🎮 GPU 4 Status:"
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader | grep "^4," | awk -F', ' '{printf "  Memory: %s used, %s free | Utilization: %s\n", $2, $3, $4}'

echo ""
echo "📝 Latest Log:"
LATEST_LOG=$(ls -t experiment3_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "  File: $LATEST_LOG"
    echo "  Last 5 lines:"
    tail -5 "$LATEST_LOG" 2>/dev/null | sed 's/^/    /'
else
    echo "  No log file found yet"
fi

echo ""
echo "=========================================="
