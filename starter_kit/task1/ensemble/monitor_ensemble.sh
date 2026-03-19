#!/bin/bash
# Monitor Ensemble Experiments Progress

cd "$(dirname "$0")"
cd ..
source venv/bin/activate

echo "=========================================="
echo "Ensemble Experiments Monitoring"
echo "=========================================="
echo "Time: $(date)"
echo ""

# Check if process is running
PROCESS=$(ps aux | grep "run_ensemble_experiments" | grep -v grep)
if [ -n "$PROCESS" ]; then
    echo " Ensemble experiments are running"
    echo "$PROCESS" | awk '{print "  PID:", $2, "| CPU:", $3"%", "| Memory:", $4"%"}'
else
    echo "Error: Ensemble experiments process not found (may have completed)"
fi

echo ""
echo " Progress by Language:"
cd ensemble

for lang in eng rus ukr; do
    echo ""
    echo "  $lang:"
    
    # Check for ensemble results
    result_dirs=$(find results -type d -name "*${lang}" 2>/dev/null | head -5)
    if [ -n "$result_dirs" ]; then
        for dir in $result_dirs; do
            ensemble_name=$(basename $(dirname $dir))
            metrics_file=$(find "$dir" -name "*_metrics.json" -type f 2>/dev/null | head -1)
            if [ -n "$metrics_file" ]; then
                rmse=$(python3 -c "import json; d=json.load(open('$metrics_file')); print(d.get('metrics', {}).get('RMSE_VA', 'N/A'))" 2>/dev/null)
                strategy=$(python3 -c "import json; d=json.load(open('$metrics_file')); print(d.get('strategy', 'N/A'))" 2>/dev/null)
                echo "    $ensemble_name ($strategy): RMSE = $rmse"
            else
                echo "    $ensemble_name: In progress..."
            fi
        done
    else
        echo "    No results yet..."
    fi
done

echo ""
echo " Latest Log:"
LATEST_LOG=$(ls -t ensemble_experiments_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "  $LATEST_LOG"
    tail -10 "$LATEST_LOG" 2>/dev/null | sed 's/^/    /'
else
    echo "  No log file found"
fi

echo ""
echo " Summary File:"
if [ -f "results/ensemble_results_summary.csv" ]; then
    echo "   Summary exists"
    echo ""
    head -5 results/ensemble_results_summary.csv 2>/dev/null | column -t -s, 2>/dev/null || head -5 results/ensemble_results_summary.csv
else
    echo "  IN PROGRESS Summary not ready yet"
fi

echo ""
echo "=========================================="
echo " Estimated Time: ~10-15 minutes"
echo "=========================================="
