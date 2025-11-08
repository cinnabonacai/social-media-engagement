#!/bin/bash
# Quick script to check training status

cd "$(dirname "$0")"

echo "Checking training status..."
echo ""

if [ -f "models/engagement_model.joblib" ]; then
    echo "✓ Training completed!"
    echo ""
    echo "Model files:"
    ls -lh models/*.joblib models/*.json 2>/dev/null
    echo ""
    echo "Next steps:"
    echo "1. Start API: python3 src/app.py"
    echo "2. Run EDA: jupyter notebook notebooks/01_eda.ipynb"
    echo "3. Generate insights: jupyter notebook notebooks/02_insights.ipynb"
else
    echo "⏳ Training in progress or not started..."
    echo ""
    if [ -f "training.log" ]; then
        echo "Last 10 lines of training log:"
        tail -10 training.log
    else
        echo "No training log found. Start training with:"
        echo "  PYTHONPATH=. python3 src/train.py"
    fi
fi

