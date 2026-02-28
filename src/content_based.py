# src/content_based.py

import pandas as pd
import numpy as np


def content_based_recommend(
    user_item_matrix: pd.DataFrame,
    products_df: pd.DataFrame,
    target_user,
    top_k=5,
) -> list:
    """
    Content-based recommendation using category affinity.

    Recommends products whose category matches the categories the user
    has interacted with, ranked by category popularity within the user's history.

    Parameters
    ----------
    user_item_matrix : pd.DataFrame
        Rows = users, Columns = product ids, Values = scores.
    products_df : pd.DataFrame
        Must contain 'product_id' and 'category' columns.
    target_user : int/str
        User to recommend for.
    top_k : int or None
        Number of product ids to return. None returns all.

    Returns
    -------
    list of product_id values.
    """
    user_ratings = user_item_matrix.loc[target_user]
    liked_products = user_ratings[user_ratings > 0].index.tolist()

    if len(liked_products) == 0:
        # Cold-start fallback: return most popular products
        popular = (
            user_item_matrix.sum(axis=0)
            .sort_values(ascending=False)
            .head(top_k if top_k else 10)
        )
        return popular.index.tolist()

    # Categories the user liked, weighted by interaction score
    liked_df = products_df[products_df["product_id"].isin(liked_products)].copy()
    liked_df["user_score"] = liked_df["product_id"].map(
        lambda pid: user_ratings.get(pid, 0)
    )
    category_weights = (
        liked_df.groupby("category")["user_score"].sum().sort_values(ascending=False)
    )

    # Candidate products (not yet interacted)
    candidates = products_df[
        (products_df["category"].isin(category_weights.index))
        & (~products_df["product_id"].isin(liked_products))
    ].copy()

    if candidates.empty:
        return []

    # Score candidates by their category weight
    candidates["content_score"] = candidates["category"].map(category_weights)
    candidates = candidates.sort_values("content_score", ascending=False)

    result = candidates["product_id"].tolist()
    if top_k is not None:
        return result[:top_k]
    return result