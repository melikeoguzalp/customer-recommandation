# src/config.py

import os

# ─── Data paths ───────────────────────────────────────────────
RAW_DATA_PATH = "data/raw"
SYNTHETIC_DATA_PATH = "data/synthetic"
PROCESSED_DATA_PATH = "data/processed"
MODELS_PATH = "models/saved_models"

# ─── Data generation ──────────────────────────────────────────
N_USERS = 1000
N_PRODUCTS_PER_CATEGORY = 15
USER_SEGMENTS = ["tech", "parent", "book_lover", "home"]
SEGMENT_PROBABILITIES = [0.3, 0.25, 0.25, 0.2]

CATEGORIES = {
    "tech": ["laptop", "phone", "headphones"],
    "parent": ["toy", "kids_book", "stroller"],
    "book_lover": ["novel", "sci_fi", "history"],
    "home": ["sofa", "lamp", "table"],
}

# ─── Implicit-feedback weights ────────────────────────────────
WEIGHT_PURCHASED = 5
WEIGHT_ADDED_TO_CART = 3
WEIGHT_WISHLIST = 2
WEIGHT_DWELL_TIME = 1  # multiplied by normalised dwell_time

# ─── Model parameters ────────────────────────────────────────
CF_TOP_K = 5  # default number of recommendations

HYBRID_CF_WEIGHT = 0.6
HYBRID_CONTENT_WEIGHT = 0.4

# ─── API settings ────────────────────────────────────────────
API_TITLE = "Customer Recommendation API"
API_VERSION = "1.0.0"
API_HOST = "127.0.0.1"
API_PORT = 8000

# ─── Ensure directories exist ────────────────────────────────
for _path in [RAW_DATA_PATH, SYNTHETIC_DATA_PATH, PROCESSED_DATA_PATH, MODELS_PATH]:
    os.makedirs(_path, exist_ok=True)