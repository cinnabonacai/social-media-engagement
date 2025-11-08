#!/bin/bash
# Quick-start script to run the complete pipeline

echo "=========================================="
echo "Social Media Engagement Prediction Pipeline"
echo "=========================================="
echo ""

# Step 1: Generate data
echo "Step 1/4: Generating synthetic data..."
python src/generate_data.py
echo ""

# Step 2: Run data pipeline
echo "Step 2/4: Running data pipeline (load, clean, split)..."
python src/data_pipeline.py
echo ""

# Step 3: Train models
echo "Step 3/4: Training models (this may take 10-30 minutes)..."
python src/train.py
echo ""

# Step 4: Summary
echo "Step 4/4: Pipeline complete!"
echo ""
echo "Next steps:"
echo "1. Run EDA notebook: jupyter notebook notebooks/01_eda.ipynb"
echo "2. Run insights notebook: jupyter notebook notebooks/02_insights.ipynb"
echo "3. Start API server: python src/app.py"
echo ""

