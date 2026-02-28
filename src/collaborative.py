# src/collaborative.py

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def user_based_cf(user_item_matrix: pd.DataFrame, target_user, top_k=5) -> pd.Series:
    """
    User-based collaborative filtering using cosine similarity.

    Parameters
    ----------
    user_item_matrix : pd.DataFrame
        Rows = users, Columns = products, Values = scores.
    target_user : int/str
        The user to generate recommendations for.
    top_k : int or None
        Number of recommendations. None returns all scored items.

    Returns
    -------
    pd.Series of product scores, sorted descending.
    """
    sim_matrix = cosine_similarity(user_item_matrix)
    sim_df = pd.DataFrame(
        sim_matrix,
        index=user_item_matrix.index,
        columns=user_item_matrix.index,
    )

    # Most similar users (exclude self)
    similar_users = sim_df[target_user].sort_values(ascending=False).drop(target_user)

    # Weighted sum over all similar users for unseen items
    target_ratings = user_item_matrix.loc[target_user]
    unseen_mask = target_ratings == 0

    weighted_scores = pd.Series(0.0, index=user_item_matrix.columns)
    sim_sum = 0.0
    for other_user, sim_score in similar_users.items():
        if sim_score <= 0:
            break
        weighted_scores += sim_score * user_item_matrix.loc[other_user]
        sim_sum += sim_score

    if sim_sum > 0:
        weighted_scores /= sim_sum

    recommendations = weighted_scores[unseen_mask]
    recommendations = recommendations[recommendations > 0].sort_values(ascending=False)

    if top_k is not None:
        return recommendations.head(top_k)
    return recommendations


def item_based_cf(user_item_matrix: pd.DataFrame, target_user, top_k=5) -> pd.Series:
    """
    Item-based collaborative filtering using cosine similarity.

    Parameters
    ----------
    user_item_matrix : pd.DataFrame
        Rows = users, Columns = products, Values = scores.
    target_user : int/str
        The user to generate recommendations for.
    top_k : int or None
        Number of recommendations. None returns all scored items.

    Returns
    -------
    pd.Series of product scores, sorted descending.
    """
    sim_matrix = cosine_similarity(user_item_matrix.T)
    sim_df = pd.DataFrame(
        sim_matrix,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns,
    )

    user_ratings = user_item_matrix.loc[target_user]
    scores = {}
    for item in user_ratings[user_ratings > 0].index:
        similar_items = sim_df[item].sort_values(ascending=False).drop(item)
        for sim_item, score in similar_items.items():
            if user_ratings[sim_item] == 0:
                scores[sim_item] = scores.get(sim_item, 0) + score * user_ratings[item]

    if not scores:
        return pd.Series(dtype=np.float64)

    result = pd.Series(scores).sort_values(ascending=False)
    if top_k is not None:
        return result.head(top_k)
    return result