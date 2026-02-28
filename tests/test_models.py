"""
Tests for collaborative, content-based, and hybrid recommendation models
and evaluation metrics.
"""

import pytest
import pandas as pd
import numpy as np
from src.collaborative import user_based_cf, item_based_cf
from src.content_based import content_based_recommend
from src.hybrid_model import hybrid_recommend
from src.evaluation import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    ndcg_at_k,
    hit_rate_at_k,
    map_at_k,
    evaluate_recommendations,
)


# ── Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def user_item_matrix():
    """Small deterministic user-item matrix for testing."""
    np.random.seed(42)
    data = np.random.randint(0, 6, size=(10, 15)).astype(float)
    # ensure some zeros for unseen items
    data[data < 2] = 0
    return pd.DataFrame(
        data,
        index=[f"user_{i}" for i in range(10)],
        columns=[f"prod_{j}" for j in range(15)],
    )


@pytest.fixture
def products_df():
    """Products metadata matching `user_item_matrix` columns."""
    categories = ["tech", "home", "books"]
    return pd.DataFrame({
        "product_id": [f"prod_{j}" for j in range(15)],
        "category": [categories[j % 3] for j in range(15)],
        "price": np.random.randint(10, 500, 15),
    })


# ── Collaborative filtering ──────────────────────────────────

class TestUserBasedCF:
    def test_returns_series(self, user_item_matrix):
        recs = user_based_cf(user_item_matrix, "user_0", top_k=5)
        assert isinstance(recs, pd.Series)

    def test_top_k_limit(self, user_item_matrix):
        recs = user_based_cf(user_item_matrix, "user_0", top_k=3)
        assert len(recs) <= 3

    def test_top_k_none_returns_all(self, user_item_matrix):
        recs = user_based_cf(user_item_matrix, "user_0", top_k=None)
        assert isinstance(recs, pd.Series)

    def test_no_already_seen_items(self, user_item_matrix):
        target = "user_0"
        recs = user_based_cf(user_item_matrix, target, top_k=None)
        seen = user_item_matrix.loc[target]
        seen_items = seen[seen > 0].index
        assert len(set(recs.index) & set(seen_items)) == 0

    def test_scores_are_positive(self, user_item_matrix):
        recs = user_based_cf(user_item_matrix, "user_0", top_k=5)
        assert (recs >= 0).all()


class TestItemBasedCF:
    def test_returns_series(self, user_item_matrix):
        recs = item_based_cf(user_item_matrix, "user_0", top_k=5)
        assert isinstance(recs, pd.Series)

    def test_top_k_limit(self, user_item_matrix):
        recs = item_based_cf(user_item_matrix, "user_0", top_k=3)
        assert len(recs) <= 3


# ── Content-based filtering ──────────────────────────────────

class TestContentBased:
    def test_returns_list(self, user_item_matrix, products_df):
        recs = content_based_recommend(
            user_item_matrix, products_df, "user_0", top_k=5
        )
        assert isinstance(recs, list)

    def test_top_k_limit(self, user_item_matrix, products_df):
        recs = content_based_recommend(
            user_item_matrix, products_df, "user_0", top_k=3
        )
        assert len(recs) <= 3

    def test_no_already_seen(self, user_item_matrix, products_df):
        target = "user_0"
        recs = content_based_recommend(
            user_item_matrix, products_df, target, top_k=None
        )
        seen = user_item_matrix.loc[target]
        seen_items = seen[seen > 0].index.tolist()
        assert len(set(recs) & set(seen_items)) == 0


# ── Hybrid model ─────────────────────────────────────────────

class TestHybrid:
    def test_returns_series(self, user_item_matrix, products_df):
        recs = hybrid_recommend(
            user_item_matrix, products_df, "user_0", top_k=5
        )
        assert isinstance(recs, pd.Series)

    def test_top_k_limit(self, user_item_matrix, products_df):
        recs = hybrid_recommend(
            user_item_matrix, products_df, "user_0", top_k=3
        )
        assert len(recs) <= 3

    def test_scores_sorted_descending(self, user_item_matrix, products_df):
        recs = hybrid_recommend(
            user_item_matrix, products_df, "user_0", top_k=5
        )
        if len(recs) > 1:
            assert list(recs.values) == sorted(recs.values, reverse=True)


# ── Evaluation metrics ───────────────────────────────────────

class TestPrecision:
    def test_basic(self):
        assert precision_at_k([1, 2, 3, 4, 5], [3, 5, 7], k=5) == pytest.approx(2 / 5)

    def test_no_relevant(self):
        assert precision_at_k([1, 2, 3], [10, 20], k=3) == pytest.approx(0.0)

    def test_all_relevant(self):
        assert precision_at_k([1, 2, 3], [1, 2, 3], k=3) == pytest.approx(1.0)


class TestRecall:
    def test_basic(self):
        assert recall_at_k([1, 2, 3, 4, 5], [3, 5, 7], k=5) == pytest.approx(2 / 3)

    def test_empty_relevant(self):
        assert recall_at_k([1, 2, 3], [], k=3) == 0.0


class TestF1:
    def test_basic(self):
        score = f1_at_k([1, 2, 3, 4, 5], [3, 5, 7], k=5)
        assert 0.0 <= score <= 1.0

    def test_zero_when_no_hits(self):
        assert f1_at_k([1, 2, 3], [10, 20], k=3) == 0.0


class TestNDCG:
    def test_basic(self):
        score = ndcg_at_k([1, 3, 5], [3, 5], k=3)
        assert 0.0 <= score <= 1.0

    def test_perfect(self):
        assert ndcg_at_k([1, 2], [1, 2], k=2) == pytest.approx(1.0)


class TestHitRate:
    def test_hit(self):
        assert hit_rate_at_k([1, 2, 3], [3, 10], k=3) == 1.0

    def test_miss(self):
        assert hit_rate_at_k([1, 2, 3], [7, 8], k=3) == 0.0


class TestMAP:
    def test_basic(self):
        score = map_at_k([1, 2, 3, 4, 5], [2, 4], k=5)
        assert 0.0 <= score <= 1.0


class TestEvaluateRecommendations:
    def test_aggregate(self):
        user_recs = {1: [10, 20, 30], 2: [20, 30, 40]}
        user_rel = {1: [10, 30], 2: [40]}
        result = evaluate_recommendations(user_recs, user_rel, k=3)
        assert "precision" in result
        assert "recall" in result
        assert "ndcg" in result
        assert "hit_rate" in result
        assert all(0 <= v <= 1 for v in result.values())
