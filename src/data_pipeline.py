"""
Data pipeline for loading, cleaning, and splitting social media post data.
"""
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_FILE,
    TRAIN_DATA_FILE,
    VAL_DATA_FILE,
    TEST_DATA_FILE,
    TARGET_COL,
    RANDOM_SEED,
    TRAIN_SIZE,
    VAL_SIZE,
    TEST_SIZE
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(file_path: Path = None) -> pd.DataFrame:
    """
    Load raw data from CSV file.
    
    Args:
        file_path: Path to raw data file. If None, uses config default.
        
    Returns:
        DataFrame with raw data
    """
    if file_path is None:
        file_path = RAW_DATA_FILE
    
    logger.info(f"Loading data from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean data by handling missing values and outliers.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    logger.info("Cleaning data...")
    df = df.copy()
    
    initial_rows = len(df)
    
    # Handle missing values
    # Fill missing numeric values with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info(f"Filled {df[col].isna().sum()} missing values in {col} with median {median_val:.2f}")
    
    # Fill missing categorical values with mode
    categorical_cols = df.select_dtypes(include=['object', 'bool']).columns
    for col in categorical_cols:
        if df[col].isna().sum() > 0:
            mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else "unknown"
            df[col].fillna(mode_val, inplace=True)
            logger.info(f"Filled missing values in {col} with mode {mode_val}")
    
    # Cap extreme follower counts (outliers)
    if "user_followers" in df.columns:
        q99 = df["user_followers"].quantile(0.99)
        df["user_followers"] = df["user_followers"].clip(upper=q99)
        logger.info(f"Capped user_followers at 99th percentile: {q99:,.0f}")
    
    # Cap extreme engagement metrics
    for col in ["likes", "comments", "shares", "saves"]:
        if col in df.columns:
            q99 = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=q99)
            logger.info(f"Capped {col} at 99th percentile: {q99:,.0f}")
    
    # Ensure engagement metrics are non-negative
    engagement_cols = ["likes", "comments", "shares", "saves", "engagement_score"]
    for col in engagement_cols:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    
    # Remove rows with invalid engagement_level
    if TARGET_COL in df.columns:
        valid_levels = ["low", "medium", "high"]
        before = len(df)
        df = df[df[TARGET_COL].isin(valid_levels)]
        removed = before - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} rows with invalid {TARGET_COL}")
    
    logger.info(f"Cleaned data: {initial_rows:,} -> {len(df):,} rows")
    return df


def create_splits(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    train_size: float = TRAIN_SIZE,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create train/validation/test splits with stratification on target.
    
    Args:
        df: Cleaned DataFrame
        target_col: Name of target column
        train_size: Proportion for training set
        val_size: Proportion for validation set
        test_size: Proportion for test set
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("Creating train/validation/test splits...")
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_size + test_size),
        stratify=df[target_col],
        random_state=random_state
    )
    
    # Second split: val vs test
    val_prop = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_prop),
        stratify=temp_df[target_col],
        random_state=random_state
    )
    
    logger.info(f"Train set: {len(train_df):,} rows ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"Validation set: {len(val_df):,} rows ({len(val_df)/len(df)*100:.1f}%)")
    logger.info(f"Test set: {len(test_df):,} rows ({len(test_df)/len(df)*100:.1f}%)")
    
    # Log target distribution
    logger.info(f"\nTarget distribution - Train:\n{train_df[target_col].value_counts()}")
    logger.info(f"\nTarget distribution - Val:\n{val_df[target_col].value_counts()}")
    logger.info(f"\nTarget distribution - Test:\n{test_df[target_col].value_counts()}")
    
    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> None:
    """
    Save train/validation/test splits to CSV files.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
    """
    logger.info("Saving data splits...")
    
    TRAIN_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_DATA_FILE, index=False)
    logger.info(f"Saved train set to {TRAIN_DATA_FILE}")
    
    val_df.to_csv(VAL_DATA_FILE, index=False)
    logger.info(f"Saved validation set to {VAL_DATA_FILE}")
    
    test_df.to_csv(TEST_DATA_FILE, index=False)
    logger.info(f"Saved test set to {TEST_DATA_FILE}")


def run_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run the complete data pipeline: load, clean, split, and save.
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("=" * 60)
    logger.info("Running data pipeline")
    logger.info("=" * 60)
    
    # Load data
    df = load_data()
    
    # Clean data
    df = clean_data(df)
    
    # Create splits
    train_df, val_df, test_df = create_splits(df)
    
    # Save splits
    save_splits(train_df, val_df, test_df)
    
    logger.info("=" * 60)
    logger.info("Data pipeline completed successfully")
    logger.info("=" * 60)
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    run_pipeline()

