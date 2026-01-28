#!/bin/bash
# Check training status of all experiments

IMPROVEMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPERIMENTS_DIR="$IMPROVEMENT_DIR/experiments"

echo "============================================================"
echo "Training Status Check"
echo "============================================================"

for exp_dir in "$EXPERIMENTS_DIR"/*; do
    if [ -d "$exp_dir" ]; then
        exp_name=$(basename "$exp_dir")
        echo ""
        echo "Experiment: $exp_name"
        echo "----------------------------------------"
        
        if [ -f "$exp_dir/training.log" ]; then
            # Check if training is running
            if pgrep -f "$exp_name" > /dev/null; then
                echo "  Status: RUNNING"
            else
                echo "  Status: COMPLETED or STOPPED"
            fi
            
            # Show last few lines
            echo "  Last log entries:"
            tail -3 "$exp_dir/training.log" | sed 's/^/    /'
            
            # Check for best model
            if [ -f "$exp_dir/best_model.pth" ]; then
                echo "  ✓ Best model saved"
                if [ -f "$exp_dir/training_results.json" ]; then
                    best_rmse=$(python3 -c "import json; d=json.load(open('$exp_dir/training_results.json')); print(f\"Best RMSE: {d.get('best_rmse', 'N/A')}\")" 2>/dev/null)
                    echo "  $best_rmse"
                fi
            else
                echo "  ⏳ No best model yet"
            fi
        else
            echo "  Status: NOT STARTED"
        fi
    fi
done

echo ""
echo "============================================================"
