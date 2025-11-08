"""
Configuration constants for the social media engagement prediction project.
"""
import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_FILE = RAW_DATA_DIR / "social_media_posts.csv"
TRAIN_DATA_FILE = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_FILE = PROCESSED_DATA_DIR / "val.csv"
TEST_DATA_FILE = PROCESSED_DATA_DIR / "test.csv"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "engagement_model.joblib"
PREPROCESSOR_FILE = MODELS_DIR / "preprocessor.joblib"
FEATURE_CONFIG_FILE = MODELS_DIR / "feature_config.json"

# Reports paths
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Random seed for reproducibility
RANDOM_SEED = 42

# Train/validation/test split ratios
TRAIN_SIZE = 0.7
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Target column names
TARGET_COL = "engagement_level"
ENGAGEMENT_SCORE_COL = "engagement_score"

# Engagement level thresholds (for binning)
ENGAGEMENT_LOW_THRESHOLD = 0.33
ENGAGEMENT_MEDIUM_THRESHOLD = 0.67

# Model parameters
CV_FOLDS = 5
N_JOBS = -1  # Use all available cores

# FastAPI settings
API_HOST = "0.0.0.0"
API_PORT = 8000

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, FIGURES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

