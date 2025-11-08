"""
Feature engineering for social media engagement prediction.
"""
import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features from raw data.
    
    Args:
        df: Input DataFrame with raw features
        
    Returns:
        DataFrame with additional engineered features
    """
    df = df.copy()
    logger.info("Creating engineered features...")
    
    # Engagement rate (with safeguard for low followers)
    # Only calculate if engagement_score exists (not available during inference)
    if "engagement_score" in df.columns:
        df["engagement_rate"] = df["engagement_score"] / np.maximum(df["user_followers"], 1)
    else:
        df["engagement_rate"] = 0.0  # Default for inference
    
    # Follower tiers (nano, micro, macro, mega)
    df["follower_tier"] = pd.cut(
        df["user_followers"],
        bins=[0, 1000, 10000, 100000, np.inf],
        labels=["nano", "micro", "macro", "mega"]
    ).astype(str)
    
    # Time-of-day buckets
    df["time_of_day"] = pd.cut(
        df["posting_hour"],
        bins=[-1, 6, 12, 18, 24],
        labels=["night", "morning", "afternoon", "evening"]
    ).astype(str)
    
    # Hashtag density (hashtags per character)
    df["hashtag_density"] = np.where(
        df["caption_length"] > 0,
        df["num_hashtags"] / df["caption_length"],
        0
    )
    
    # High hashtag density flag
    df["high_hashtag_density"] = (df["hashtag_density"] > 0.05).astype(int)
    
    # Interaction features
    df["creator_x_video"] = (
        (df["user_is_creator"].astype(int)) *
        (df["post_type"].isin(["video", "reel"]).astype(int))
    )
    
    df["creator_x_reel"] = (
        (df["user_is_creator"].astype(int)) *
        (df["post_type"] == "reel").astype(int)
    )
    
    # Optimal video duration flag (15-60 seconds)
    df["optimal_video_duration"] = (
        (df["media_duration_sec"] >= 15) &
        (df["media_duration_sec"] <= 60)
    ).astype(int)
    
    # Peak posting time (evening hours 18-21)
    df["peak_posting_time"] = (
        (df["posting_hour"] >= 18) & (df["posting_hour"] <= 21)
    ).astype(int)
    
    # Weekend posting
    df["is_weekend"] = (df["posting_dayofweek"] >= 5).astype(int)
    
    # Account maturity (older accounts might have different engagement)
    df["account_maturity_months"] = df["user_account_age_days"] / 30
    df["mature_account"] = (df["account_maturity_months"] > 24).astype(int)
    
    # Follower-to-following ratio
    df["follower_following_ratio"] = df["user_followers"] / np.maximum(df["user_following"], 1)
    
    # Log-transformed features (for skewed distributions)
    df["log_followers"] = np.log1p(df["user_followers"])
    # Note: log_engagement_score is not included as a feature since it's derived from the target
    
    logger.info(f"Created {len([c for c in df.columns if c not in ['post_id', 'user_id']])} features")
    return df


def get_feature_columns() -> Tuple[List[str], List[str], List[str]]:
    """
    Get lists of numeric, categorical, and binary feature columns.
    
    Returns:
        Tuple of (numeric_features, categorical_features, binary_features)
    """
    numeric_features = [
        "caption_length",
        "num_hashtags",
        "num_mentions",
        "media_duration_sec",
        "posting_hour",
        "posting_dayofweek",
        "user_followers",
        "user_following",
        "user_account_age_days",
        "historical_avg_engagement_rate",
        "engagement_rate",
        "hashtag_density",
        "account_maturity_months",
        "follower_following_ratio",
        "log_followers"
    ]
    
    categorical_features = [
        "post_type",
        "follower_tier",
        "time_of_day"
    ]
    
    binary_features = [
        "has_hashtags",
        "has_mentions",
        "user_is_creator",
        "high_hashtag_density",
        "creator_x_video",
        "creator_x_reel",
        "optimal_video_duration",
        "peak_posting_time",
        "is_weekend",
        "mature_account"
    ]
    
    return numeric_features, categorical_features, binary_features


def create_preprocessing_pipeline(
    numeric_features: List[str],
    categorical_features: List[str],
    binary_features: List[str]
) -> ColumnTransformer:
    """
    Create sklearn preprocessing pipeline.
    
    Args:
        numeric_features: List of numeric feature names
        categorical_features: List of categorical feature names
        binary_features: List of binary feature names
        
    Returns:
        ColumnTransformer with preprocessing steps
    """
    # Numeric features: standardize
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    
    # Categorical features: one-hot encode
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))
    ])
    
    # Binary features: pass through (already 0/1)
    binary_transformer = Pipeline(steps=[
        ("passthrough", "passthrough")
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
            ("bin", binary_transformer, binary_features)
        ],
        remainder="drop"
    )
    
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Get feature names after preprocessing.
    
    Args:
        preprocessor: Fitted ColumnTransformer
        
    Returns:
        List of feature names
    """
    feature_names = []
    
    # Numeric features
    if "num" in [t[0] for t in preprocessor.transformers_]:
        numeric_features = [t[2] for t in preprocessor.transformers_ if t[0] == "num"][0]
        feature_names.extend(numeric_features)
    
    # Categorical features (one-hot encoded)
    if "cat" in [t[0] for t in preprocessor.transformers_]:
        cat_transformer = [t[1] for t in preprocessor.transformers_ if t[0] == "cat"][0]
        if hasattr(cat_transformer, "named_steps") and "onehot" in cat_transformer.named_steps:
            onehot = cat_transformer.named_steps["onehot"]
            if hasattr(onehot, "get_feature_names_out"):
                cat_features = [t[2] for t in preprocessor.transformers_ if t[0] == "cat"][0]
                cat_names = onehot.get_feature_names_out(cat_features)
                feature_names.extend(cat_names)
    
    # Binary features
    if "bin" in [t[0] for t in preprocessor.transformers_]:
        binary_features = [t[2] for t in preprocessor.transformers_ if t[0] == "bin"][0]
        feature_names.extend(binary_features)
    
    return feature_names

