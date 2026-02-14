"""
Search Pipelines
================

Two entry points that mirror the two API endpoints:

  • ``text_search(query)`` – user types a natural-language description.
  • ``image_search(image_bytes)`` – user uploads a photo.

Both follow the same three-stage flow:

    ┌───────────┐     ┌──────────────┐     ┌────────────┐
    │  ENCODE   │ ──▶ │  RETRIEVE    │ ──▶ │  RERANK    │
    │ (CLIP)    │     │ (FAISS k-NN) │     │ (α·sim +   │
    └───────────┘     └──────────────┘     │ (1-α)·meta)│
                                           └────────────┘

Text search pipeline
--------------------
  1. Encode query text with CLIP → query embedding.
  2. Extract query concepts from text (for metadata overlap).
  3. Search FAISS for top-k nearest image embeddings.
  4. Rerank candidates using cosine + semantic overlap.
  5. Format results for the API response.

Image search pipeline
---------------------
  1. Encode uploaded image with CLIP → query embedding.
  2. Search FAISS for top-k nearest image embeddings.
  3. Generate semantic tags for the *query* image (to enable
     metadata reranking even without text).
  4. Rerank candidates.
  5. Format results.
"""

from __future__ import annotations

import logging
from io import BytesIO

from app.config import settings
from app.models import RecommendationItem, SearchResponse
from app.services.clip_service import CLIPService
from app.services.metadata_service import MetadataService
from app.services.reranker import rerank
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _format_results(
    raw: list[dict],
    query_type: str,
) -> SearchResponse:
    """Convert raw candidate dicts into the API response schema."""
    items: list[RecommendationItem] = []
    for r in raw:
        items.append(
            RecommendationItem(
                image=r["filename"],
                image_url=f"/images/{r['filename']}",
                score=r.get("score", r.get("similarity_score", 0.0)),
                similarity_score=r.get("similarity_score", 0.0),
                category=r.get("category", "Jewelry"),
                tags=r.get("tags", []),
                explanation=r.get("explanation", ""),
            )
        )
    return SearchResponse(results=items, query_type=query_type, total=len(items))


# ── Text Search ─────────────────────────────────────────────────────────

def text_search(
    query: str,
    clip_service: CLIPService,
    metadata_service: MetadataService,
    vector_store: VectorStore,
) -> SearchResponse:
    """End-to-end text-based jewelry search."""
    logger.info("Text search: '%s'", query)

    # 1. Encode query text into the joint embedding space
    query_embedding = clip_service.encode_text(query)

    # 2. Extract query concepts for metadata reranking
    query_concepts = metadata_service.extract_query_concepts(query)
    logger.debug("Query concepts: %s", query_concepts)

    # 3. Retrieve candidates from FAISS
    candidates = vector_store.search(query_embedding, top_k=settings.top_k)

    if not candidates:
        return SearchResponse(results=[], query_type="text", total=0)

    # 4. Rerank
    reranked = rerank(candidates, query_concepts)

    # 5. Format
    return _format_results(reranked, query_type="text")


# ── Image Search ────────────────────────────────────────────────────────

def image_search(
    image_bytes: bytes,
    clip_service: CLIPService,
    metadata_service: MetadataService,
    vector_store: VectorStore,
) -> SearchResponse:
    """End-to-end image-based jewelry search."""
    logger.info("Image search (upload %d bytes)", len(image_bytes))

    # 1. Encode uploaded image
    query_embedding = clip_service.encode_image(image_bytes)

    # 2. Retrieve candidates
    candidates = vector_store.search(query_embedding, top_k=settings.top_k)

    if not candidates:
        return SearchResponse(results=[], query_type="image", total=0)

    # 3. Generate tags for the query image to enable metadata reranking
    query_meta = metadata_service.generate_tags(image_bytes)
    query_concepts = [tag.lower() for tag in query_meta.get("tags", [])]
    logger.debug("Query image tags: %s", query_concepts)

    # 4. Rerank
    reranked = rerank(candidates, query_concepts)

    # 5. Format
    return _format_results(reranked, query_type="image")
