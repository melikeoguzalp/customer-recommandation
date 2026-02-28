# api/schemas.py

from pydantic import BaseModel, Field
from typing import List, Optional


class RecommendRequest(BaseModel):
    """Request body for recommendation endpoints."""
    user_id: int = Field(..., description="Target user id", examples=[1])
    top_k: int = Field(5, ge=1, le=50, description="Number of recommendations")


class RecommendResponse(BaseModel):
    """Response body for recommendation endpoints."""
    user_id: int
    method: str = Field(..., description="Algorithm used", examples=["hybrid"])
    recommended_products: List[int]


class HealthResponse(BaseModel):
    """Response body for health check."""
    status: str
    total_users: int
    total_products: int