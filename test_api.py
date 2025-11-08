#!/usr/bin/env python3
"""
Simple script to test the FastAPI prediction endpoint.
"""
import requests
import json
import sys

API_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint."""
    print("Testing /health endpoint...")
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        print(f"✓ Health check passed: {response.json()}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Health check failed: {e}")
        return False

def test_predict():
    """Test the predict endpoint with a sample post."""
    print("\nTesting /predict endpoint...")
    
    sample_post = {
        "user_id": "u123",
        "post_type": "reel",
        "caption_length": 140,
        "has_hashtags": True,
        "num_hashtags": 5,
        "has_mentions": False,
        "num_mentions": 0,
        "media_duration_sec": 30,
        "posting_hour": 20,
        "posting_dayofweek": 5,
        "user_followers": 25000,
        "user_following": 300,
        "user_account_age_days": 800,
        "user_is_creator": True,
        "historical_avg_engagement_rate": 0.045
    }
    
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=sample_post,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        response.raise_for_status()
        result = response.json()
        print(f"✓ Prediction successful!")
        print(f"  Engagement Level: {result['engagement_level']}")
        print(f"  Confidence: {result['confidence']:.2%}")
        print(f"  Probabilities:")
        for level, prob in result['probabilities'].items():
            print(f"    - {level}: {prob:.2%}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Prediction failed: {e}")
        if hasattr(e.response, 'text'):
            print(f"  Response: {e.response.text}")
        return False

def main():
    """Run all API tests."""
    print("=" * 60)
    print("FastAPI Service Test")
    print("=" * 60)
    
    # Test health
    if not test_health():
        print("\n⚠️  API server may not be running.")
        print("   Start it with: python src/app.py")
        sys.exit(1)
    
    # Test prediction
    if not test_predict():
        print("\n⚠️  Prediction test failed.")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)

if __name__ == "__main__":
    main()

