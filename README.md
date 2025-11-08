# Social Media Engagement Prediction

A complete end-to-end data science project for predicting and analyzing post engagement on a large-scale social media platform (Meta-like). This project includes data generation, exploratory data analysis, feature engineering, model training, and a production-ready FastAPI inference service.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Modeling Approach](#modeling-approach)
- [API Documentation](#api-documentation)
- [Insights & Recommendations](#insights--recommendations)
- [Future Enhancements](#future-enhancements)

## 🎯 Overview

This project addresses a critical business problem at a social media platform: **predicting post engagement levels** to help content creators optimize their strategy and enable the platform to improve content recommendations.

### Business Goals

1. **Predict engagement level** (low/medium/high) based on content, user, and context features
2. **Generate actionable insights** for content strategy (what to post, when to post, who to target)

### Key Features

- Synthetic dataset generation with realistic distributions and correlations
- Comprehensive EDA with visualizations
- Feature engineering with domain-specific features
- Multiple model comparison (Logistic Regression, Random Forest, XGBoost)
- Production-ready FastAPI inference service
- Product-analytics style insights and recommendations

## 📁 Project Structure

```
social-media-engagement/
├── data/
│   ├── raw/              # Raw synthetic data
│   └── processed/        # Train/val/test splits
├── notebooks/
│   ├── 01_eda.ipynb      # Exploratory data analysis
│   └── 02_insights.ipynb # Product analytics insights
├── src/
│   ├── __init__.py
│   ├── config.py         # Configuration constants
│   ├── generate_data.py  # Synthetic data generation
│   ├── data_pipeline.py  # Data loading and cleaning
│   ├── features.py       # Feature engineering
│   ├── train.py          # Model training script
│   └── app.py            # FastAPI inference service
├── models/               # Saved models and preprocessors
├── reports/
│   ├── figures/          # Generated plots and visualizations
│   └── engagement_insights.md  # Insights report
├── requirements.txt      # Python dependencies
├── pyproject.toml       # Project metadata
└── README.md            # This file
```

## 📊 Dataset

The project uses a **synthetic dataset** of 50,000+ social media posts with realistic distributions and correlations. Each post includes:

### Features

- **Post metadata**: `post_id`, `user_id`, `post_type` (image/video/text/reel/story)
- **Content features**: `caption_length`, `has_hashtags`, `num_hashtags`, `has_mentions`, `num_mentions`, `media_duration_sec`
- **Timing features**: `posting_hour` (0-23), `posting_dayofweek` (0-6)
- **User features**: `user_followers`, `user_following`, `user_account_age_days`, `user_is_creator`, `historical_avg_engagement_rate`
- **Engagement metrics**: `likes`, `comments`, `shares`, `saves`
- **Derived targets**: `engagement_score` (weighted sum), `engagement_level` (low/medium/high)

### Data Characteristics

- Realistic correlations (e.g., videos/reels have higher engagement, evening posts perform better)
- Power-law distributions for follower counts
- Balanced engagement level distribution (~33% each)
- Missing values and outliers handled in preprocessing

## 🚀 Installation

### Prerequisites

- Python 3.11+
- pip or conda

### Setup

1. **Clone or navigate to the project directory**:
```bash
cd social-media-engagement
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## 💻 Usage

### 1. Generate Synthetic Data

Generate the synthetic dataset (50,000 posts):

```bash
python src/generate_data.py
```

This creates `data/raw/social_media_posts.csv`.

### 2. Run Data Pipeline

Load, clean, and split the data:

```bash
python src/data_pipeline.py
```

This creates train/validation/test splits in `data/processed/`.

### 3. Exploratory Data Analysis

Open and run the EDA notebook:

```bash
jupyter notebook notebooks/01_eda.ipynb
```

Or use JupyterLab:

```bash
jupyter lab notebooks/01_eda.ipynb
```

The notebook generates visualizations saved to `reports/figures/`.

### 4. Train Models

Train and compare models (Logistic Regression, Random Forest, XGBoost):

```bash
python src/train.py
```

This will:
- Load and prepare features
- Train 3 models with cross-validation
- Select the best model (based on Macro F1)
- Save model artifacts to `models/`
- Generate evaluation plots to `reports/figures/`

**Note**: Training may take 10-30 minutes depending on your hardware due to hyperparameter tuning.

### 5. Generate Insights

Run the insights notebook:

```bash
jupyter notebook notebooks/02_insights.ipynb
```

This generates product-analytics style insights and recommendations.

### 6. Start FastAPI Inference Service

Start the inference service:

```bash
python src/app.py
```

Or using uvicorn directly:

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.

## 🤖 Modeling Approach

### Problem Type

- **Primary**: Multi-class classification (low/medium/high engagement)
- **Secondary**: Regression (engagement_score) - optional

### Models Compared

1. **Logistic Regression**: Baseline linear model with L2 regularization
2. **Random Forest**: Ensemble of decision trees with hyperparameter tuning
3. **XGBoost**: Gradient boosting with cross-validation

### Feature Engineering

- **Engagement rate**: `engagement_score / user_followers` (with safeguards)
- **Follower tiers**: Bucketized into nano/micro/macro/mega
- **Time features**: Time-of-day buckets, weekend flag, peak hours
- **Interaction features**: Creator × video, optimal video duration
- **Hashtag density**: `num_hashtags / caption_length`
- **Log transformations**: For skewed features (followers, engagement)

### Evaluation Metrics

- **Classification**: Accuracy, Macro F1, Per-class Precision/Recall, Confusion Matrix
- **Model Selection**: Best model selected based on validation Macro F1 score

### Model Persistence

Saved artifacts:
- `models/engagement_model.joblib`: Trained model
- `models/preprocessor.joblib`: Feature preprocessing pipeline
- `models/feature_config.json`: Feature configuration

## 🔌 API Documentation

### Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true
}
```

### Predict Engagement

```bash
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

Response:
```json
{
  "engagement_level": "high",
  "probabilities": {
    "low": 0.15,
    "medium": 0.25,
    "high": 0.60
  },
  "confidence": 0.60
}
```

### Interactive API Documentation

Visit `http://localhost:8000/docs` for Swagger UI with interactive API documentation.

## 📈 Insights & Recommendations

### Key Findings

1. **Reels and videos** drive highest engagement (80%+ lift for optimal content)
2. **Peak posting hours** (6-9 PM) show 20-30% engagement lift
3. **Creator accounts** have 40-50% higher engagement rates
4. **Optimal hashtag count**: 5-8 hashtags perform best
5. **Video duration**: 15-60 seconds is optimal

### Content Strategy Recommendations

- **What to post**: Prioritize reels and videos over images/text
- **When to post**: Schedule for 6-9 PM, especially on weekends
- **Who to target**: Creator accounts drive highest engagement
- **How to optimize**: Use 5-8 hashtags, keep videos 15-60 seconds

See `reports/engagement_insights.md` for detailed insights and recommendations.

## 🔮 Future Enhancements

### Data & Features

- [ ] Incorporate real platform data (with proper anonymization)
- [ ] Add text embeddings from captions (BERT, GPT)
- [ ] Include image/video features (computer vision)
- [ ] Add user graph features (follower network, interactions)
- [ ] Temporal features (trending topics, seasonality)

### Modeling

- [ ] Deep learning models (Neural Networks, Transformers)
- [ ] Multi-task learning (predict likes, comments, shares separately)
- [ ] Online learning for model updates
- [ ] Explainability (SHAP, LIME)

### Infrastructure

- [ ] Batch scoring pipeline (Airflow, Prefect)
- [ ] Real-time streaming inference (Kafka, Kafka)
- [ ] Model monitoring and drift detection
- [ ] A/B testing framework
- [ ] Dashboard (Streamlit, Dash, or Meta-internal tools)

### Production

- [ ] Containerization (Docker)
- [ ] Cloud deployment (AWS, GCP, Azure)
- [ ] CI/CD pipeline
- [ ] Monitoring and alerting (Prometheus, Grafana)
- [ ] Feature store integration

## 🏢 Integration with Meta-Style Analytics Ecosystem

This project is designed to fit into a larger analytics ecosystem at a company like Meta:

### Batch Scoring
- Models can be deployed for batch scoring of historical posts
- Integration with data warehouses (Hive, Presto) for large-scale scoring
- Scheduled jobs for daily/weekly engagement predictions

### Real-time Inference
- FastAPI service can be containerized and deployed to Kubernetes
- Integration with recommendation systems for real-time scoring
- Caching layer (Redis) for frequently accessed predictions

### Dashboards & Reporting
- Integration with internal analytics dashboards (Tableau, Looker, Meta-internal tools)
- Automated reports for content creators
- Executive dashboards for engagement trends

### Experimentation
- A/B testing framework to validate model recommendations
- Feature flags for gradual rollout
- Multi-armed bandit for optimal content suggestions

## 📝 License

This is a demonstration project for educational purposes.

## 👥 Author

Built as a comprehensive data science project demonstrating end-to-end ML pipeline development, similar to what a Data Scientist / Product Data Scientist at Meta would build for content/engagement optimization.

---

**Note**: This project uses synthetic data. In a production environment at Meta, this would use real, anonymized platform data with proper privacy and security measures.

