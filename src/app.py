"""
FastAPI inference service for engagement level prediction.
"""
import logging
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

from src.config import MODEL_FILE, PREPROCESSOR_FILE, FEATURE_CONFIG_FILE
from src.features import create_features, get_feature_columns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Social Media Engagement Prediction API",
    description="Predict engagement levels for social media posts",
    version="0.1.0"
)

# Global variables for model and preprocessor
model = None
preprocessor = None
feature_config = None
all_features = None


class PostRequest(BaseModel):
    """Request schema for post prediction."""
    user_id: str = Field(..., description="User ID")
    post_type: str = Field(..., description="Post type: image, video, text, reel, story")
    caption_length: int = Field(..., ge=0, description="Caption length in characters")
    has_hashtags: bool = Field(..., description="Whether post has hashtags")
    num_hashtags: int = Field(..., ge=0, description="Number of hashtags")
    has_mentions: bool = Field(..., description="Whether post has mentions")
    num_mentions: int = Field(..., ge=0, description="Number of mentions")
    media_duration_sec: float = Field(..., ge=0, description="Media duration in seconds")
    posting_hour: int = Field(..., ge=0, le=23, description="Posting hour (0-23)")
    posting_dayofweek: int = Field(..., ge=0, le=6, description="Posting day of week (0=Monday, 6=Sunday)")
    user_followers: int = Field(..., ge=0, description="User follower count")
    user_following: int = Field(..., ge=0, description="User following count")
    user_account_age_days: int = Field(..., ge=0, description="Account age in days")
    user_is_creator: bool = Field(..., description="Whether user is a creator account")
    historical_avg_engagement_rate: float = Field(..., ge=0, le=1, description="Historical average engagement rate")


class PredictionResponse(BaseModel):
    """Response schema for predictions."""
    engagement_level: str = Field(..., description="Predicted engagement level: low, medium, or high")
    probabilities: Dict[str, float] = Field(..., description="Probability for each engagement level")
    confidence: float = Field(..., description="Confidence score (max probability)")


def load_model_artifacts():
    """Load model, preprocessor, and feature config at startup."""
    global model, preprocessor, feature_config, all_features
    
    logger.info("Loading model artifacts...")
    
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")
    if not PREPROCESSOR_FILE.exists():
        raise FileNotFoundError(f"Preprocessor file not found: {PREPROCESSOR_FILE}")
    if not FEATURE_CONFIG_FILE.exists():
        raise FileNotFoundError(f"Feature config file not found: {FEATURE_CONFIG_FILE}")
    
    model = joblib.load(MODEL_FILE)
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    
    with open(FEATURE_CONFIG_FILE, "r") as f:
        feature_config = json.load(f)
    
    all_features = feature_config["all_features"]
    
    logger.info("Model artifacts loaded successfully")
    logger.info(f"Model type: {type(model).__name__}")
    logger.info(f"Number of features: {len(all_features)}")


@app.on_event("startup")
async def startup_event():
    """Load model artifacts on startup."""
    try:
        load_model_artifacts()
    except Exception as e:
        logger.error(f"Failed to load model artifacts: {e}")
        raise


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_engagement(post: PostRequest) -> PredictionResponse:
    """
    Predict engagement level for a social media post.
    
    Args:
        post: Post features as JSON
        
    Returns:
        PredictionResponse with engagement level and probabilities
    """
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert request to DataFrame
        post_dict = post.dict()
        # Add dummy engagement metrics (not used for prediction)
        post_dict["likes"] = 0
        post_dict["comments"] = 0
        post_dict["shares"] = 0
        post_dict["saves"] = 0
        post_dict["engagement_score"] = 0
        post_dict["engagement_rate"] = 0
        post_dict["post_id"] = "dummy"
        
        df = pd.DataFrame([post_dict])
        
        # Create engineered features
        df = create_features(df)
        
        # Select features in correct order
        X = df[all_features]
        
        # Preprocess
        X_processed = preprocessor.transform(X)
        
        # Predict
        engagement_level = model.predict(X_processed)[0]
        probabilities = model.predict_proba(X_processed)[0]
        
        # Get class names
        if hasattr(model, "classes_"):
            class_names = model.classes_
        else:
            class_names = ["low", "medium", "high"]
        
        # Create probability dictionary
        prob_dict = {str(class_name): float(prob) for class_name, prob in zip(class_names, probabilities)}
        
        # Confidence is max probability
        confidence = float(np.max(probabilities))
        
        return PredictionResponse(
            engagement_level=str(engagement_level),
            probabilities=prob_dict,
            confidence=confidence
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Social Media Engagement Prediction API",
        "version": "0.1.0",
        "endpoints": {
            "/health": "Health check",
            "/predict": "Predict engagement level (POST)",
            "/docs": "API documentation (Swagger UI)"
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "src.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

