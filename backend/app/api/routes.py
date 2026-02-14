"""
FastAPI route definitions.

Endpoints
---------
POST /recommend/text   – text-based jewelry search
POST /recommend/image  – image-based jewelry search
POST /admin/ingest     – (re)build the vector index from disk images
GET  /health           – liveness/readiness probe
GET  /images/{name}    – serve a dataset image to the frontend
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models import SearchResponse, TextSearchRequest
from app.services.search import image_search, text_search

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Text search ─────────────────────────────────────────────────────────

@router.post("/recommend/text", response_model=SearchResponse)
async def recommend_text(body: TextSearchRequest):
    """Search jewelry by natural-language description.

    The query is encoded by CLIP into the joint vision-language space,
    then matched against all indexed image embeddings.  Results are
    reranked with semantic metadata overlap.
    """
    from app.main import clip_svc, meta_svc, store  # deferred to avoid circular

    try:
        return text_search(
            query=body.query,
            clip_service=clip_svc,
            metadata_service=meta_svc,
            vector_store=store,
        )
    except Exception:
        logger.exception("Text search failed")
        raise HTTPException(status_code=500, detail="Search failed – please try again.")


# ── Image search ────────────────────────────────────────────────────────

@router.post("/recommend/image", response_model=SearchResponse)
async def recommend_image(file: UploadFile = File(...)):
    """Search jewelry by uploading a reference image.

    The image is encoded by CLIP, then matched against the index.
    Metadata tags are auto-generated for the query image and used
    during reranking.
    """
    from app.main import clip_svc, meta_svc, store

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        image_bytes = await file.read()
        return image_search(
            image_bytes=image_bytes,
            clip_service=clip_svc,
            metadata_service=meta_svc,
            vector_store=store,
        )
    except Exception:
        logger.exception("Image search failed")
        raise HTTPException(status_code=500, detail="Image search failed – please try again.")


# ── Admin: trigger ingestion ────────────────────────────────────────────

@router.post("/admin/ingest")
async def ingest():
    """Re-index all images in the dataset directory.

    This rebuilds the FAISS index and regenerates semantic metadata
    from scratch.  Safe to call repeatedly (idempotent).
    """
    from app.main import clip_svc, meta_svc, store
    from app.services.ingestion import run_ingestion

    try:
        count = run_ingestion(clip_svc, meta_svc, store)
        return {"status": "ok", "images_indexed": count}
    except Exception:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=500, detail="Ingestion failed.")


# ── Health check ────────────────────────────────────────────────────────

@router.get("/health")
async def health():
    from app.main import store
    return {
        "status": "healthy",
        "index_size": store.size,
    }
