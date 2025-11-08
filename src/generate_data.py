"""
Generate synthetic social media post data with realistic distributions and correlations.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from src.config import RAW_DATA_FILE, RANDOM_SEED

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

np.random.seed(RANDOM_SEED)


def generate_synthetic_posts(n_posts: int = 50000) -> pd.DataFrame:
    """
    Generate synthetic social media post data with realistic patterns.
    
    Args:
        n_posts: Number of posts to generate
        
    Returns:
        DataFrame with synthetic post data
    """
    logger.info(f"Generating {n_posts:,} synthetic posts...")
    
    # Post IDs
    post_ids = [f"post_{i:06d}" for i in range(n_posts)]
    
    # User IDs (fewer users than posts - some users post multiple times)
    n_users = int(n_posts * 0.3)  # ~30% of posts are unique users
    user_ids = [f"user_{i:05d}" for i in range(n_users)]
    user_id_list = np.random.choice(user_ids, size=n_posts, replace=True)
    
    # Post types with realistic distribution
    post_types = np.random.choice(
        ["image", "video", "text", "reel", "story"],
        size=n_posts,
        p=[0.35, 0.15, 0.20, 0.25, 0.05]  # Images most common, stories least
    )
    
    # Caption length (log-normal distribution, most posts have short captions)
    caption_length = np.random.lognormal(mean=4.0, sigma=0.8, size=n_posts).astype(int)
    caption_length = np.clip(caption_length, 0, 500)  # Cap at 500 chars
    
    # Hashtags (correlated with engagement)
    has_hashtags = np.random.binomial(1, 0.75, size=n_posts).astype(bool)
    num_hashtags = np.where(
        has_hashtags,
        np.random.poisson(lam=5, size=n_posts),
        0
    )
    num_hashtags = np.clip(num_hashtags, 0, 30)  # Cap at 30 hashtags
    
    # Mentions
    has_mentions = np.random.binomial(1, 0.25, size=n_posts).astype(bool)
    num_mentions = np.where(
        has_mentions,
        np.random.poisson(lam=2, size=n_posts),
        0
    )
    num_mentions = np.clip(num_mentions, 0, 10)
    
    # Media duration (only for video/reel/story)
    media_duration_sec = np.zeros(n_posts, dtype=float)
    video_mask = np.isin(post_types, ["video", "reel", "story"])
    media_duration_sec[video_mask] = np.random.lognormal(
        mean=3.5, sigma=0.6, size=video_mask.sum()
    )
    media_duration_sec = np.clip(media_duration_sec, 0, 300)  # Cap at 5 minutes
    
    # Posting time (hour 0-23)
    posting_hour = np.random.choice(24, size=n_posts, p=_get_hour_distribution())
    
    # Posting day of week (0=Monday, 6=Sunday)
    posting_dayofweek = np.random.choice(7, size=n_posts)
    
    # User features (create per-user, then map to posts)
    user_features = {}
    for uid in user_ids:
        # Followers (power law distribution - few users have many followers)
        followers = int(np.random.lognormal(mean=7, sigma=2))
        followers = np.clip(followers, 10, 10_000_000)  # Cap at 10M
        
        # Following (correlated with followers but lower)
        following = int(np.random.lognormal(mean=5.5, sigma=1.5))
        following = np.clip(following, 0, min(followers * 2, 5000))
        
        # Account age (days)
        account_age_days = np.random.randint(30, 3650)  # 1 month to 10 years
        
        # Creator status (more likely if high followers)
        is_creator = np.random.binomial(1, min(0.1 + (followers / 1_000_000) * 0.5, 0.8))
        
        # Historical engagement rate (correlated with creator status and followers)
        base_rate = 0.02
        creator_boost = 0.03 if is_creator else 0
        follower_boost = min(np.log10(followers + 1) * 0.005, 0.02)
        historical_rate = base_rate + creator_boost + follower_boost + np.random.normal(0, 0.01)
        historical_rate = np.clip(historical_rate, 0.001, 0.15)
        
        user_features[uid] = {
            "user_followers": followers,
            "user_following": following,
            "user_account_age_days": account_age_days,
            "user_is_creator": bool(is_creator),
            "historical_avg_engagement_rate": historical_rate
        }
    
    # Map user features to posts
    user_followers = [user_features[uid]["user_followers"] for uid in user_id_list]
    user_following = [user_features[uid]["user_following"] for uid in user_id_list]
    user_account_age_days = [user_features[uid]["user_account_age_days"] for uid in user_id_list]
    user_is_creator = [user_features[uid]["user_is_creator"] for uid in user_id_list]
    historical_avg_engagement_rate = [user_features[uid]["historical_avg_engagement_rate"] for uid in user_id_list]
    
    # Generate engagement metrics with realistic correlations
    likes, comments, shares, saves = _generate_engagement(
        n_posts=n_posts,
        post_types=post_types,
        user_followers=np.array(user_followers),
        user_is_creator=np.array(user_is_creator),
        posting_hour=posting_hour,
        posting_dayofweek=posting_dayofweek,
        media_duration_sec=media_duration_sec,
        num_hashtags=num_hashtags,
        historical_avg_engagement_rate=np.array(historical_avg_engagement_rate)
    )
    
    # Calculate engagement score (weighted sum)
    engagement_score = (
        likes * 1.0 +
        comments * 3.0 +  # Comments are more valuable
        shares * 5.0 +    # Shares are most valuable
        saves * 2.0       # Saves indicate strong interest
    )
    
    # Normalize engagement score by followers (with safeguards)
    engagement_rate = engagement_score / np.maximum(user_followers, 1)
    
    # Bin engagement level based on normalized score percentiles
    # Use quantiles to create balanced classes
    score_percentiles = pd.Series(engagement_rate).rank(pct=True)
    engagement_level = pd.cut(
        score_percentiles,
        bins=[0, 0.33, 0.67, 1.0],
        labels=["low", "medium", "high"]
    ).astype(str)
    
    # Create DataFrame
    df = pd.DataFrame({
        "post_id": post_ids,
        "user_id": user_id_list,
        "post_type": post_types,
        "caption_length": caption_length,
        "has_hashtags": has_hashtags,
        "num_hashtags": num_hashtags,
        "has_mentions": has_mentions,
        "num_mentions": num_mentions,
        "media_duration_sec": media_duration_sec,
        "posting_hour": posting_hour,
        "posting_dayofweek": posting_dayofweek,
        "user_followers": user_followers,
        "user_following": user_following,
        "user_account_age_days": user_account_age_days,
        "user_is_creator": user_is_creator,
        "historical_avg_engagement_rate": historical_avg_engagement_rate,
        "likes": likes,
        "comments": comments,
        "shares": shares,
        "saves": saves,
        "engagement_score": engagement_score,
        "engagement_rate": engagement_rate,
        "engagement_level": engagement_level
    })
    
    logger.info(f"Generated {len(df):,} posts")
    logger.info(f"Engagement level distribution:\n{df['engagement_level'].value_counts()}")
    
    return df


def _get_hour_distribution() -> np.ndarray:
    """Get realistic posting hour distribution (more posts in evening)."""
    # Higher probability for evening hours (17-22)
    probs = np.ones(24) * 0.02  # Base probability
    probs[17:23] = 0.08  # Evening boost
    probs[12:15] = 0.05  # Lunch boost
    probs[0:6] = 0.01    # Night low
    return probs / probs.sum()


def _generate_engagement(
    n_posts: int,
    post_types: np.ndarray,
    user_followers: np.ndarray,
    user_is_creator: np.ndarray,
    posting_hour: np.ndarray,
    posting_dayofweek: np.ndarray,
    media_duration_sec: np.ndarray,
    num_hashtags: np.ndarray,
    historical_avg_engagement_rate: np.ndarray
) -> tuple:
    """
    Generate engagement metrics with realistic correlations.
    
    Returns:
        Tuple of (likes, comments, shares, saves) arrays
    """
    # Base engagement (scaled by followers)
    base_engagement = user_followers * historical_avg_engagement_rate
    
    # Post type multipliers
    type_multipliers = {
        "reel": 1.8,      # Reels perform best
        "video": 1.5,     # Videos perform well
        "story": 1.2,     # Stories are ephemeral but engaging
        "image": 1.0,     # Baseline
        "text": 0.7       # Text posts typically lower engagement
    }
    type_mult = np.array([type_multipliers[pt] for pt in post_types])
    
    # Creator boost
    creator_mult = np.where(user_is_creator, 1.4, 1.0)
    
    # Time of day effect (evening hours 18-21 perform best)
    hour_mult = np.ones(n_posts)
    hour_mult[(posting_hour >= 18) & (posting_hour <= 21)] = 1.3
    hour_mult[(posting_hour >= 12) & (posting_hour <= 14)] = 1.1
    hour_mult[(posting_hour >= 0) & (posting_hour <= 6)] = 0.7
    
    # Day of week effect (weekends slightly better)
    day_mult = np.where(posting_dayofweek >= 5, 1.1, 1.0)  # Saturday/Sunday
    
    # Video duration effect (optimal around 30-60 seconds)
    duration_mult = np.ones(n_posts)
    video_mask = media_duration_sec > 0
    duration_mult[video_mask] = np.where(
        (media_duration_sec[video_mask] >= 15) & (media_duration_sec[video_mask] <= 60),
        1.2,
        np.where(media_duration_sec[video_mask] < 15, 0.9, 1.0)
    )
    
    # Hashtag effect (moderate number of hashtags helps)
    hashtag_mult = np.where(
        (num_hashtags >= 3) & (num_hashtags <= 10),
        1.15,
        np.where(num_hashtags > 20, 0.9, 1.0)  # Too many hashtags can hurt
    )
    
    # Combined multiplier
    total_mult = type_mult * creator_mult * hour_mult * day_mult * duration_mult * hashtag_mult
    
    # Generate base engagement with noise
    expected_engagement = base_engagement * total_mult
    engagement = np.random.lognormal(
        mean=np.log(expected_engagement + 1),
        sigma=0.5
    )
    
    # Split into different engagement types
    # Likes are most common
    likes = np.random.poisson(lam=engagement * 0.85)
    
    # Comments are rarer (about 5-10% of likes)
    comment_rate = 0.08 + np.random.normal(0, 0.02, n_posts)
    comment_rate = np.clip(comment_rate, 0.02, 0.15)
    comments = np.random.poisson(lam=engagement * comment_rate)
    
    # Shares are even rarer (about 2-5% of likes)
    share_rate = 0.03 + np.random.normal(0, 0.01, n_posts)
    share_rate = np.clip(share_rate, 0.01, 0.08)
    shares = np.random.poisson(lam=engagement * share_rate)
    
    # Saves are moderate (about 3-7% of likes)
    save_rate = 0.05 + np.random.normal(0, 0.015, n_posts)
    save_rate = np.clip(save_rate, 0.02, 0.10)
    saves = np.random.poisson(lam=engagement * save_rate)
    
    return likes, comments, shares, saves


if __name__ == "__main__":
    df = generate_synthetic_posts(n_posts=50000)
    RAW_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_FILE, index=False)
    logger.info(f"Saved synthetic data to {RAW_DATA_FILE}")

