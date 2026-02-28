# src/hybrid_model.py

import pandas as pd
import numpy as np
from src.collaborative import user_based_cf, item_based_cf
from src.content_based import content_based_recommend
from src.config import HYBRID_CF_WEIGHT, HYBRID_CONTENT_WEIGHT


def hybrid_recommend(
    user_item_matrix: pd.DataFrame,
    products_df: pd.DataFrame,
    target_user,
    top_k: int = 5,
) -> pd.Series:
    """
    Hybrid recommendation combining collaborative filtering scores
    with content-based filtering scores using a weighted sum.

    Parameters
    ----------
    user_item_matrix : pd.DataFrame
        User-item interaction matrix.
    products_df : pd.DataFrame
        Products metadata with 'product_id' and 'category'.
    target_user : int/str
        The user to recommend for.
    top_k : int
        Number of top items to return.

    Returns
    -------
    pd.Series indexed by product_id with hybrid scores, sorted descending.
    """
    # ── Collaborative filtering scores ──
    cf_scores = user_based_cf(user_item_matrix, target_user, top_k=None)

    # Normalise CF scores to [0, 1]
    if len(cf_scores) > 0 and cf_scores.max() > 0:
        cf_scores = cf_scores / cf_scores.max()

    # ── Content-based scores ──
    content_list = content_based_recommend(
        user_item_matrix, products_df, target_user, top_k=None
    )
    # Convert list to scored Series (rank-based: highest-ranked item gets 1.0)
    if content_list:
        n = len(content_list)
        content_scores = pd.Series(
            [(n - i) / n for i in range(n)],
            index=content_list,
        )
    else:
        content_scores = pd.Series(dtype=np.float64)

    # ── Combine scores ──
    all_items = set(cf_scores.index) | set(content_scores.index)
    hybrid_scores = {}
    for item in all_items:
        cf_val = cf_scores.get(item, 0.0)
        cb_val = content_scores.get(item, 0.0)
        hybrid_scores[item] = HYBRID_CF_WEIGHT * cf_val + HYBRID_CONTENT_WEIGHT * cb_val

    if not hybrid_scores:
        return pd.Series(dtype=np.float64)

    result = pd.Series(hybrid_scores).sort_values(ascending=False)
    return result.head(top_k)