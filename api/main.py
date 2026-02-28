# api/main.py

from fastapi import FastAPI, HTTPException
import pandas as pd

from src.utils import load_user_item_matrix
from src.collaborative import user_based_cf, item_based_cf
from src.content_based import content_based_recommend
from src.hybrid_model import hybrid_recommend
from src.config import API_TITLE, API_VERSION
from api.schemas import RecommendRequest, RecommendResponse, HealthResponse

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description="Hybrid product recommendation system combining collaborative "
                "filtering and content-based filtering.",
)

# ── Load data once at startup ─────────────────────────────────
user_item_matrix = load_user_item_matrix()
products_df = pd.read_csv("data/synthetic/products.csv")


def _validate_user(user_id: int):
    if user_id not in user_item_matrix.index:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found.")


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/", tags=["General"])
def root():
    return {"message": "Customer Recommendation API is running."}


@app.get("/health", response_model=HealthResponse, tags=["General"])
def health():
    """Health check with basic data stats."""
    return {
        "status": "ok",
        "total_users": int(user_item_matrix.shape[0]),
        "total_products": int(user_item_matrix.shape[1]),
    }


@app.post("/recommend/collaborative", response_model=RecommendResponse, tags=["Recommendations"])
def recommend_collaborative(req: RecommendRequest):
    """User-based collaborative filtering recommendations."""
    _validate_user(req.user_id)
    recs = user_based_cf(user_item_matrix, req.user_id, top_k=req.top_k)
    return {
        "user_id": req.user_id,
        "method": "collaborative",
        "recommended_products": recs.index.tolist(),
    }


@app.post("/recommend/content", response_model=RecommendResponse, tags=["Recommendations"])
def recommend_content(req: RecommendRequest):
    """Content-based filtering recommendations."""
    _validate_user(req.user_id)
    recs = content_based_recommend(
        user_item_matrix, products_df, req.user_id, top_k=req.top_k
    )
    return {
        "user_id": req.user_id,
        "method": "content",
        "recommended_products": recs,
    }


@app.post("/recommend/hybrid", response_model=RecommendResponse, tags=["Recommendations"])
def recommend_hybrid(req: RecommendRequest):
    """Hybrid recommendations (collaborative + content-based)."""
    _validate_user(req.user_id)
    recs = hybrid_recommend(
        user_item_matrix, products_df, target_user=req.user_id, top_k=req.top_k
    )
    return {
        "user_id": req.user_id,
        "method": "hybrid",
        "recommended_products": recs.index.tolist(),
    }