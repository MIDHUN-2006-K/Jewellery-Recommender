"""
Pydantic models (schemas) for API requests, responses, and internal data.
"""

from pydantic import BaseModel, Field


# ── API Request Schemas ──────────────────────────────────────────────────

class TextSearchRequest(BaseModel):
    """Body of POST /recommend/text."""
    query: str = Field(..., min_length=1, max_length=512,
                       description="Natural-language description of desired jewelry.")


# ── API Response Schemas ─────────────────────────────────────────────────

class RecommendationItem(BaseModel):
    """Single result returned to the frontend."""
    image: str = Field(..., description="Original filename, e.g. 'ring_001.jpg'")
    image_url: str = Field(..., description="Serving URL like '/images/ring_001.jpg'")
    score: float = Field(..., ge=0, le=1, description="Final reranked score 0-1")
    similarity_score: float = Field(..., ge=0, le=1, description="Raw cosine similarity")
    category: str = Field("Jewelry", description="Detected category tag")
    tags: list[str] = Field(default_factory=list,
                            description="Semantic metadata tags")
    explanation: str = Field("", description="Human-readable match reason")


class SearchResponse(BaseModel):
    """Envelope returned by both search endpoints."""
    results: list[RecommendationItem]
    query_type: str = Field(..., description="'text' or 'image'")
    total: int = Field(..., description="Number of results returned")


# ── Internal Data Schemas ────────────────────────────────────────────────

class ImageMetadata(BaseModel):
    """Persisted alongside each embedding in the metadata store."""
    filename: str
    tags: list[str] = Field(default_factory=list)
    category: str = "Jewelry"
    embedding_index: int = Field(..., description="Row index inside FAISS")
