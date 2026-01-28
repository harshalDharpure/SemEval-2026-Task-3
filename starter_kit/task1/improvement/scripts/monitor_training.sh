#!/bin/bash
# Monitor training progress

IMPROVEMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENTS_DIR="$IMPROVEMENT_DIR/experiments"

echo "============================================================"
echo "Training Monitor - $(date)"
echo "============================================================"

for exp_dir in "$EXPERIMENTS_DIR"/*; do
    if [ -d "$exp_dir" ] && [ -f "$exp_dir/training.log" ]; then
        exp_name=$(basename "$exp_dir")
        echo ""
        echo "📊 $exp_name"
        echo "----------------------------------------"
        
        # Check if process is running
        if pgrep -f "$exp_name" > /dev/null 2>&1; then
            echo "  ✅ Status: RUNNING"
        else
            echo "  ⏸️  Status: COMPLETED or STOPPED"
        fi
        
        # Show latest progress
        if [ -f "$exp_dir/training.log" ]; then
            echo "  Latest progress:"
            tail -5 "$exp_dir/training.log" | grep -E "(Epoch|Train Loss|Val RMSE|Saved best)" | tail -3 | sed 's/^/    /'
        fi
        
        # Check for best model
        if [ -f "$exp_dir/best_model.pth" ]; then
            size=$(du -h "$exp_dir/best_model.pth" | cut -f1)
            echo "  ✓ Best model: $size"
            if [ -f "$exp_dir/training_results.json" ]; then
                best_rmse=$(python3 -c "import json; d=json.load(open('$exp_dir/training_results.json')); print(f\"{d.get('best_rmse', 'N/A'):.4f}\")" 2>/dev/null)
                echo "  📈 Best RMSE: $best_rmse"
            fi
        fi
    fi
done

echo ""
echo "============================================================"
echo "To monitor continuously: watch -n 30 ./monitor_training.sh"
echo "============================================================"
