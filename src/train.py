"""
Training script for engagement level classification models.
"""
import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, Any
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Try to import xgboost (optional)
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception as e:
    # Catch any error (ImportError, OSError, XGBoostError, etc.)
    XGBOOST_AVAILABLE = False
    xgb = None

from src.config import (
    TRAIN_DATA_FILE,
    VAL_DATA_FILE,
    TEST_DATA_FILE,
    MODEL_FILE,
    PREPROCESSOR_FILE,
    FEATURE_CONFIG_FILE,
    FIGURES_DIR,
    TARGET_COL,
    RANDOM_SEED,
    CV_FOLDS,
    N_JOBS
)
from src.features import (
    create_features,
    get_feature_columns,
    create_preprocessing_pipeline,
    get_feature_names
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Log xgboost availability
if not XGBOOST_AVAILABLE:
    logger.warning("XGBoost not available - will skip XGBoost model training")


def load_data() -> tuple:
    """Load train, validation, and test datasets."""
    logger.info("Loading datasets...")
    train_df = pd.read_csv(TRAIN_DATA_FILE)
    val_df = pd.read_csv(VAL_DATA_FILE)
    test_df = pd.read_csv(TEST_DATA_FILE)
    
    logger.info(f"Train: {len(train_df):,} rows")
    logger.info(f"Val: {len(val_df):,} rows")
    logger.info(f"Test: {len(test_df):,} rows")
    
    return train_df, val_df, test_df


def prepare_data(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    """Prepare features and targets."""
    logger.info("Preparing features and targets...")
    
    # Create engineered features
    train_df = create_features(train_df)
    val_df = create_features(val_df)
    test_df = create_features(test_df)
    
    # Get feature columns
    numeric_features, categorical_features, binary_features = get_feature_columns()
    all_features = numeric_features + categorical_features + binary_features
    
    # Prepare X and y
    X_train = train_df[all_features]
    y_train = train_df[TARGET_COL]
    
    X_val = val_df[all_features]
    y_val = val_df[TARGET_COL]
    
    X_test = test_df[all_features]
    y_test = test_df[TARGET_COL]
    
    # Create and fit preprocessing pipeline
    logger.info("Fitting preprocessing pipeline...")
    preprocessor = create_preprocessing_pipeline(
        numeric_features,
        categorical_features,
        binary_features
    )
    preprocessor.fit(X_train)
    
    # Transform data
    X_train_processed = preprocessor.transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    
    # Get feature names
    feature_names = get_feature_names(preprocessor)
    
    logger.info(f"Processed features shape: {X_train_processed.shape}")
    logger.info(f"Number of features: {len(feature_names)}")
    
    return (
        X_train_processed, y_train,
        X_val_processed, y_val,
        X_test_processed, y_test,
        preprocessor,
        feature_names,
        all_features
    )


def train_logistic_regression(X_train: np.ndarray, y_train: pd.Series, cv_folds: int = CV_FOLDS) -> Dict[str, Any]:
    """Train and evaluate Logistic Regression model."""
    logger.info("Training Logistic Regression...")
    
    # Hyperparameter grid
    param_grid = {
        "C": [0.1, 1.0, 10.0],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
        "max_iter": [1000],
        "multi_class": ["multinomial"]
    }
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        LogisticRegression(random_state=RANDOM_SEED),
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=N_JOBS,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"Best CV F1 (macro): {grid_search.best_score_:.4f}")
    logger.info(f"Best parameters: {grid_search.best_params_}")
    
    return {
        "model": grid_search.best_estimator_,
        "best_score": grid_search.best_score_,
        "best_params": grid_search.best_params_,
        "model_name": "Logistic Regression"
    }


def train_random_forest(X_train: np.ndarray, y_train: pd.Series, cv_folds: int = CV_FOLDS) -> Dict[str, Any]:
    """Train and evaluate Random Forest model."""
    logger.info("Training Random Forest...")
    
    # Hyperparameter grid
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=N_JOBS),
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=N_JOBS,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"Best CV F1 (macro): {grid_search.best_score_:.4f}")
    logger.info(f"Best parameters: {grid_search.best_params_}")
    
    return {
        "model": grid_search.best_estimator_,
        "best_score": grid_search.best_score_,
        "best_params": grid_search.best_params_,
        "model_name": "Random Forest"
    }


def train_xgboost(X_train: np.ndarray, y_train: pd.Series, cv_folds: int = CV_FOLDS) -> Dict[str, Any]:
    """Train and evaluate XGBoost model."""
    logger.info("Training XGBoost...")
    
    # Hyperparameter grid
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1],
        "subsample": [0.8, 1.0]
    }
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        xgb.XGBClassifier(random_state=RANDOM_SEED, n_jobs=N_JOBS, eval_metric="mlogloss"),
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=N_JOBS,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"Best CV F1 (macro): {grid_search.best_score_:.4f}")
    logger.info(f"Best parameters: {grid_search.best_params_}")
    
    return {
        "model": grid_search.best_estimator_,
        "best_score": grid_search.best_score_,
        "best_params": grid_search.best_params_,
        "model_name": "XGBoost"
    }


def evaluate_model(
    model: Any,
    X_val: np.ndarray,
    y_val: pd.Series,
    X_test: np.ndarray,
    y_test: pd.Series,
    model_name: str
) -> Dict[str, Any]:
    """Evaluate model on validation and test sets."""
    logger.info(f"Evaluating {model_name}...")
    
    # Validation predictions
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)
    
    # Test predictions
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)
    
    # Validation metrics
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_f1_macro = f1_score(y_val, y_val_pred, average="macro")
    val_f1_per_class = f1_score(y_val, y_val_pred, average=None)
    
    # Test metrics
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_f1_macro = f1_score(y_test, y_test_pred, average="macro")
    test_f1_per_class = f1_score(y_test, y_test_pred, average=None)
    
    logger.info(f"{model_name} - Validation Accuracy: {val_accuracy:.4f}, F1 (macro): {val_f1_macro:.4f}")
    logger.info(f"{model_name} - Test Accuracy: {test_accuracy:.4f}, F1 (macro): {test_f1_macro:.4f}")
    
    return {
        "val_accuracy": val_accuracy,
        "val_f1_macro": val_f1_macro,
        "val_f1_per_class": val_f1_per_class.tolist(),
        "test_accuracy": test_accuracy,
        "test_f1_macro": test_f1_macro,
        "test_f1_per_class": test_f1_per_class.tolist(),
        "y_test_pred": y_test_pred,
        "y_test_proba": y_test_proba,
        "y_test": y_test
    }


def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, model_name: str, save_path: Path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    classes = sorted(y_true.unique())
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved confusion matrix to {save_path}")


def plot_feature_importance(model: Any, feature_names: list, model_name: str, save_path: Path, top_n: int = 20):
    """Plot feature importance for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        logger.info(f"{model_name} does not support feature importance")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(top_n), importances[indices])
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel("Feature Importance")
    plt.title(f"Top {top_n} Feature Importances - {model_name}")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved feature importance plot to {save_path}")


def main():
    """Main training pipeline."""
    logger.info("=" * 60)
    logger.info("Starting model training pipeline")
    logger.info("=" * 60)
    
    # Load data
    train_df, val_df, test_df = load_data()
    
    # Prepare features
    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        preprocessor,
        feature_names,
        all_features
    ) = prepare_data(train_df, val_df, test_df)
    
    # Train models
    models = {}
    
    # Logistic Regression
    lr_result = train_logistic_regression(X_train, y_train)
    lr_eval = evaluate_model(
        lr_result["model"],
        X_val, y_val,
        X_test, y_test,
        lr_result["model_name"]
    )
    models["lr"] = {**lr_result, **lr_eval}
    
    # Random Forest
    rf_result = train_random_forest(X_train, y_train)
    rf_eval = evaluate_model(
        rf_result["model"],
        X_val, y_val,
        X_test, y_test,
        rf_result["model_name"]
    )
    models["rf"] = {**rf_result, **rf_eval}
    
    # XGBoost (if available)
    if XGBOOST_AVAILABLE:
        xgb_result = train_xgboost(X_train, y_train)
        xgb_eval = evaluate_model(
            xgb_result["model"],
            X_val, y_val,
            X_test, y_test,
            xgb_result["model_name"]
        )
        models["xgb"] = {**xgb_result, **xgb_eval}
    else:
        logger.info("Skipping XGBoost training (not available)")
    
    # Select best model (based on validation F1 macro)
    best_model_key = max(models.keys(), key=lambda k: models[k]["val_f1_macro"])
    best_model = models[best_model_key]
    
    logger.info("=" * 60)
    logger.info("Model Comparison Summary")
    logger.info("=" * 60)
    for key, model_info in models.items():
        logger.info(f"{model_info['model_name']}:")
        logger.info(f"  Val F1 (macro): {model_info['val_f1_macro']:.4f}")
        logger.info(f"  Test F1 (macro): {model_info['test_f1_macro']:.4f}")
    
    logger.info(f"\nBest model: {best_model['model_name']} (Val F1: {best_model['val_f1_macro']:.4f})")
    
    # Save best model and preprocessor
    logger.info("Saving best model and preprocessor...")
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model["model"], MODEL_FILE)
    joblib.dump(preprocessor, PREPROCESSOR_FILE)
    
    # Save feature config
    feature_config = {
        "feature_names": feature_names,
        "all_features": all_features,
        "numeric_features": [f for f in all_features if f in get_feature_columns()[0]],
        "categorical_features": [f for f in all_features if f in get_feature_columns()[1]],
        "binary_features": [f for f in all_features if f in get_feature_columns()[2]]
    }
    with open(FEATURE_CONFIG_FILE, "w") as f:
        json.dump(feature_config, f, indent=2)
    
    # Generate plots
    logger.info("Generating evaluation plots...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Confusion matrix for best model
    plot_confusion_matrix(
        y_test,
        best_model["y_test_pred"],
        best_model["model_name"],
        FIGURES_DIR / "confusion_matrix_best_model.png"
    )
    
    # Feature importance for tree-based models
    if best_model_key in ["rf", "xgb"]:
        plot_feature_importance(
            best_model["model"],
            feature_names,
            best_model["model_name"],
            FIGURES_DIR / "feature_importance_best_model.png"
        )
    
    # Print detailed classification report
    logger.info("\n" + "=" * 60)
    logger.info("Detailed Classification Report (Test Set)")
    logger.info("=" * 60)
    logger.info("\n" + classification_report(y_test, best_model["y_test_pred"]))
    
    logger.info("=" * 60)
    logger.info("Training pipeline completed successfully")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

