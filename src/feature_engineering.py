# src/feature_engineering.py

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# -----------------------------
# CONFIG
# -----------------------------
SYNTHETIC_DATA_PATH = "data/synthetic"
PROCESSED_DATA_PATH = "data/processed"


# -----------------------------
# FEATURE ENGINEERING FUNCTIONS
# -----------------------------

def encode_categoricals(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Label-encode categorical columns in-place and return the DataFrame."""
    df = df.copy()
    le = LabelEncoder()
    for col in columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def scale_numericals(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Min-Max scale numerical columns to [0, 1] and return the DataFrame."""
    df = df.copy()
    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df


def build_user_item_matrix(events: pd.DataFrame,
                           user_col: str = "user_id",
                           item_col: str = "product_id",
                           value_col: str = "score") -> pd.DataFrame:
    """
    Build a user-item matrix from an events/interactions DataFrame.
    If value_col doesn't exist, computes an implicit feedback score.
    """
    df = events.copy()
    if value_col not in df.columns:
        df = compute_implicit_score(df)
    matrix = df.pivot_table(
        index=user_col,
        columns=item_col,
        values=value_col,
        fill_value=0,
    )
    return matrix


def compute_implicit_score(events: pd.DataFrame) -> pd.DataFrame:
    """
    Compute implicit feedback score from event columns:
      purchased * 5 + added_to_cart * 3 + wishlist * 2 + normalised dwell_time
    """
    df = events.copy()
    df["score"] = (
        df["purchased"] * 5
        + df["added_to_cart"] * 3
        + df["wishlist"] * 2
        + (df["dwell_time"] / df["dwell_time"].max()) * 1
    )
    return df


def compute_customer_stats(events: pd.DataFrame,
                           user_col: str = "user_id") -> pd.DataFrame:
    """Aggregate per-customer statistics from interaction data."""
    stats = events.groupby(user_col).agg(
        n_interactions=("product_id", "count"),
        avg_score=("score", "mean") if "score" in events.columns else ("purchased", "mean"),
        total_purchased=("purchased", "sum"),
    ).reset_index()
    # ensure column names are consistent
    if "avg_score" not in stats.columns:
        stats = stats.rename(columns={"mean": "avg_score"})
    return stats


def compute_product_stats(events: pd.DataFrame,
                          item_col: str = "product_id") -> pd.DataFrame:
    """Aggregate per-product statistics from interaction data."""
    stats = events.groupby(item_col).agg(
        n_interactions=("user_id", "count"),
        purchase_rate=("purchased", "mean"),
        avg_dwell_time=("dwell_time", "mean"),
    ).reset_index()
    return stats


def add_interaction_features(events: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features to interaction data."""
    df = events.copy()
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
        df["interaction_year"] = ts.dt.year
        df["interaction_month"] = ts.dt.month
        df["interaction_dayofweek"] = ts.dt.dayofweek
    return df


# -----------------------------
# MAIN (run as script)
# -----------------------------

def run_pipeline():
    """Full feature-engineering pipeline: load events → build matrix → save."""
    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

    events = pd.read_csv(os.path.join(SYNTHETIC_DATA_PATH, "events.csv"))
    events = compute_implicit_score(events)

    user_item_matrix = build_user_item_matrix(events)
    user_item_matrix.to_csv(os.path.join(PROCESSED_DATA_PATH, "user_item_matrix.csv"))

    print("User-Item matrix created and saved to",
          os.path.join(PROCESSED_DATA_PATH, "user_item_matrix.csv"))
    print(user_item_matrix.shape)
    print(user_item_matrix.head())


if __name__ == "__main__":
    run_pipeline()