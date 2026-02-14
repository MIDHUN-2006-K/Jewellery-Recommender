"""
Jewelry Recommender – FastAPI Application
==========================================

Entry point that wires together all services and mounts the API.

Architecture Overview
---------------------

    ┌──────────────────────────────────────────────────────────┐
    │                     FastAPI Server                       │
    │                                                          │
    │  POST /recommend/text ──┐                                │
    │  POST /recommend/image ─┤                                │
    │  POST /admin/ingest ────┤                                │
    │  GET  /health ──────────┤                                │
    │  GET  /images/{name} ───┘                                │
    └────────────┬─────────────────────────────────────────────┘
                 │
    ┌────────────▼─────────────────────────────────────────────┐
    │              Service Layer (app/services/)                │
    │                                                          │
    │  ┌────────────┐   ┌────────────────┐   ┌──────────────┐ │
    │  │ CLIPService │   │MetadataService │   │ VectorStore  │ │
    │  │ (encode img │   │(zero-shot tags)│   │ (FAISS index)│ │
    │  │  & text)    │   │                │   │              │ │
    │  └──────┬──────┘   └───────┬────────┘   └──────┬───────┘ │
    │         │                  │                    │         │
    │  ┌──────▼──────────────────▼────────────────────▼──────┐ │
    │  │  IngestionPipeline  /  SearchPipeline  /  Reranker  │ │
    │  └─────────────────────────────────────────────────────┘ │
    └──────────────────────────────────────────────────────────┘

Data Flow – Text Search
-----------------------
  User query "gold floral ring"
    → CLIP text encoder → 512-d embedding
    → FAISS cosine search → top-20 candidates
    → Reranker (α·cosine + (1-α)·tag_overlap) → top-10
    → JSON response → frontend grid

Data Flow – Image Search
------------------------
  User uploads ring.jpg
    → CLIP image encoder → 512-d embedding
    → FAISS cosine search → top-20 candidates
    → Zero-shot on query image → query tags
    → Reranker → top-10
    → JSON response → frontend grid

Data Flow – Ingestion
---------------------
  images/*.jpg
    → CLIP batch encode → (N, 512) matrix
    → Zero-shot per image → semantic tags
    → FAISS IndexFlatIP.add(matrix)
    → metadata.json written to storage/
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.services.clip_service import CLIPService
from app.services.metadata_service import MetadataService
from app.services.vector_store import VectorStore

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── Global service singletons (initialised in lifespan) ─────────────
clip_svc: CLIPService
meta_svc: MetadataService
store: VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle hook.

    On startup we:
      1. Load the CLIP model.
      2. Instantiate the metadata & vector-store services.
      3. If no persisted index exists AND images are present,
         run ingestion automatically.
    """
    global clip_svc, meta_svc, store

    logger.info("=" * 60)
    logger.info("  Jewelry Recommender – starting up")
    logger.info("=" * 60)

    # 1. CLIP model
    clip_svc = CLIPService()

    # 2. Dependent services
    meta_svc = MetadataService(clip_svc)
    store = VectorStore(dim=clip_svc.embed_dim)

    # 3. Auto-ingest if index is empty but images exist
    if store.size == 0:
        from app.services.ingestion import discover_images, run_ingestion
        images = discover_images()
        if images:
            logger.info("No existing index – running first-time ingestion …")
            run_ingestion(clip_svc, meta_svc, store)
        else:
            logger.warning(
                "No index and no images found in %s. "
                "Add images and call POST /admin/ingest.",
                settings.image_dir,
            )

    logger.info("Ready – index holds %d vectors", store.size)

    yield  # ← app is running

    logger.info("Shutting down …")


# ── FastAPI app ─────────────────────────────────────────────────────
app = FastAPI(
    title="Jewelry Recommender API",
    description="Multimodal RAG-based jewelry recommendation & similarity search",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS – allow the React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve dataset images as static files so the frontend can display them
settings.image_dir.mkdir(parents=True, exist_ok=True)
app.mount("/images", StaticFiles(directory=str(settings.image_dir)), name="images")

# Register API routes
from app.api.routes import router  # noqa: E402
app.include_router(router)
