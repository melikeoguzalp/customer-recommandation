"""
Tests for feature engineering functions.
"""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import (
    encode_categoricals,
    scale_numericals,
    build_user_item_matrix,
    compute_implicit_score,
    compute_customer_stats,
    compute_product_stats,
    add_interaction_features,
)


@pytest.fixture
def sample_events():
    """Minimal interaction data mimicking the synthetic events."""
    np.random.seed(42)
    return pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3],
        "product_id": [10, 20, 10, 30, 20],
        "event_view": [1, 1, 1, 1, 1],
        "dwell_time": [15.0, 30.0, 45.0, 10.0, 60.0],
        "added_to_cart": [1, 0, 1, 0, 1],
        "purchased": [1, 0, 0, 0, 1],
        "wishlist": [0, 1, 0, 0, 0],
    })


@pytest.fixture
def sample_products():
    return pd.DataFrame({
        "product_id": [10, 20, 30],
        "category": ["Electronics", "Books", "Clothing"],
        "price": [100.0, 25.5, 45.0],
    })


# ── encode / scale ───────────────────────────────────────────

def test_encode_categoricals(sample_products):
    encoded = encode_categoricals(sample_products.copy(), ["category"])
    assert encoded["category"].dtype in [np.int32, np.int64, int]
    assert encoded["category"].nunique() == 3


def test_scale_numericals(sample_products):
    scaled = scale_numericals(sample_products.copy(), ["price"])
    assert scaled["price"].min() >= 0.0
    assert scaled["price"].max() <= 1.0


# ── implicit score ────────────────────────────────────────────

def test_compute_implicit_score(sample_events):
    scored = compute_implicit_score(sample_events)
    assert "score" in scored.columns
    assert scored["score"].min() >= 0


# ── user-item matrix ─────────────────────────────────────────

def test_build_user_item_matrix(sample_events):
    scored = compute_implicit_score(sample_events)
    matrix = build_user_item_matrix(scored)
    assert matrix.shape == (3, 3)  # 3 users x 3 products
    assert matrix.loc[1, 10] > 0  # user 1 bought product 10


# ── aggregation stats ────────────────────────────────────────

def test_compute_customer_stats(sample_events):
    scored = compute_implicit_score(sample_events)
    stats = compute_customer_stats(scored)
    assert "n_interactions" in stats.columns
    assert len(stats) == 3


def test_compute_product_stats(sample_events):
    stats = compute_product_stats(sample_events)
    assert "n_interactions" in stats.columns
    assert len(stats) == 3


# ── time features ────────────────────────────────────────────

def test_add_interaction_features_with_timestamp():
    df = pd.DataFrame({
        "user_id": [1, 2],
        "product_id": [10, 20],
        "timestamp": pd.to_datetime(["2023-01-01", "2023-06-15"]),
    })
    enriched = add_interaction_features(df)
    assert "interaction_year" in enriched.columns
    assert "interaction_month" in enriched.columns
    assert "interaction_dayofweek" in enriched.columns


def test_add_interaction_features_without_timestamp(sample_events):
    enriched = add_interaction_features(sample_events)
    # No timestamp column → should return same columns
    assert "interaction_year" not in enriched.columns
