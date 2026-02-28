# src/evaluation.py

import numpy as np


def precision_at_k(recommended, relevant, k=5):
    """Precision@K: fraction of recommended items in top-k that are relevant."""
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    return len([r for r in recommended_k if r in relevant_set]) / k


def recall_at_k(recommended, relevant, k=5):
    """Recall@K: fraction of relevant items that appear in top-k."""
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    if len(relevant_set) == 0:
        return 0.0
    return len([r for r in recommended_k if r in relevant_set]) / len(relevant_set)


def f1_at_k(recommended, relevant, k=5):
    """F1@K: harmonic mean of Precision@K and Recall@K."""
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def ndcg_at_k(recommended, relevant, k=5):
    """Normalized Discounted Cumulative Gain at K."""
    recommended_k = recommended[:k]
    relevant_set = set(relevant)

    dcg = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant_set:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because positions are 1-indexed

    # Ideal DCG: all relevant items at the top
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def hit_rate_at_k(recommended, relevant, k=5):
    """Hit Rate@K: 1 if at least one relevant item is in top-k, else 0."""
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    return 1.0 if len(set(recommended_k) & relevant_set) > 0 else 0.0


def map_at_k(recommended, relevant, k=5):
    """Mean Average Precision at K for a single user."""
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    hits = 0
    sum_precision = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant_set:
            hits += 1
            sum_precision += hits / (i + 1)
    if len(relevant_set) == 0:
        return 0.0
    return sum_precision / min(len(relevant_set), k)


def evaluate_recommendations(user_recommendations: dict, user_relevant: dict, k=5):
    """
    Evaluate recommendations across all users.
    
    Parameters
    ----------
    user_recommendations : dict
        {user_id: [recommended_item_ids]}
    user_relevant : dict
        {user_id: [relevant_item_ids]}
    k : int
        Number of top recommendations to evaluate.
    
    Returns
    -------
    dict with average precision, recall, f1, ndcg, hit_rate, map.
    """
    metrics = {"precision": [], "recall": [], "f1": [], "ndcg": [], "hit_rate": [], "map": []}

    for user_id in user_recommendations:
        recs = user_recommendations[user_id]
        rel = user_relevant.get(user_id, [])
        metrics["precision"].append(precision_at_k(recs, rel, k))
        metrics["recall"].append(recall_at_k(recs, rel, k))
        metrics["f1"].append(f1_at_k(recs, rel, k))
        metrics["ndcg"].append(ndcg_at_k(recs, rel, k))
        metrics["hit_rate"].append(hit_rate_at_k(recs, rel, k))
        metrics["map"].append(map_at_k(recs, rel, k))

    return {name: float(np.mean(values)) for name, values in metrics.items()}