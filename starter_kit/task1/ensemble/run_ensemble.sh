#!/bin/bash
# Quick script to run ensemble experiments

cd "$(dirname "$0")"
cd ..

# Activate virtual environment
source venv/bin/activate

# Run ensemble experiments
cd ensemble
python3 run_ensemble_experiments.py \
    --ensembles exp1_exp3 \
    --strategies all \
    --languages eng rus ukr

echo ""
echo "✅ Ensemble experiments completed!"
echo "Check results in: ensemble/results/"
