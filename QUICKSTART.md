# Quick Start Guide

Get up and running with the Social Media Engagement Prediction project in minutes!

## Prerequisites

- Python 3.11+
- pip

## Installation

```bash
# 1. Navigate to project directory
cd social-media-engagement

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Run Complete Pipeline

Use the provided script to run everything:

```bash
./run_pipeline.sh
```

Or run steps manually:

```bash
# Step 1: Generate synthetic data (50k posts)
python src/generate_data.py

# Step 2: Process and split data
python src/data_pipeline.py

# Step 3: Train models (takes 10-30 minutes)
python src/train.py
```

## Explore the Data

```bash
# Open EDA notebook
jupyter notebook notebooks/01_eda.ipynb

# Open insights notebook
jupyter notebook notebooks/02_insights.ipynb
```

## Start Inference API

```bash
python src/app.py
```

Then test the API:

```bash
# Health check
curl http://localhost:8000/health

# Make a prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "u123",
    "post_type": "reel",
    "caption_length": 140,
    "has_hashtags": true,
    "num_hashtags": 5,
    "has_mentions": false,
    "num_mentions": 0,
    "media_duration_sec": 30,
    "posting_hour": 20,
    "posting_dayofweek": 5,
    "user_followers": 25000,
    "user_following": 300,
    "user_account_age_days": 800,
    "user_is_creator": true,
    "historical_avg_engagement_rate": 0.045
  }'
```

## View API Documentation

Open your browser to: `http://localhost:8000/docs`

## Project Structure

- `data/raw/` - Raw synthetic data
- `data/processed/` - Train/val/test splits
- `notebooks/` - Jupyter notebooks for EDA and insights
- `src/` - Source code (data pipeline, features, training, API)
- `models/` - Saved models and preprocessors
- `reports/` - Generated plots and insights

## Next Steps

1. Read the full [README.md](README.md) for detailed documentation
2. Explore the [insights report](reports/engagement_insights.md)
3. Customize the models and features for your use case

## Troubleshooting

**Issue**: Import errors when running scripts
- **Solution**: Make sure you're in the project root directory and virtual environment is activated

**Issue**: Model files not found when starting API
- **Solution**: Run `python src/train.py` first to generate model artifacts

**Issue**: Jupyter notebook can't find modules
- **Solution**: Make sure you've installed dependencies: `pip install -r requirements.txt`

