"""
FAISS Vector Store
==================

Manages a FAISS flat (exact) index plus a sidecar JSON metadata file.

Design for future migration
----------------------------
This module exposes a clean interface (`add`, `search`, `save`, `load`)
that can be swapped for Pinecone / Weaviate / Qdrant later by
implementing the same contract behind a different class.  The rest of
the app only ever calls `VectorStore.search(query_vec, top_k)` and
gets back `(distances, indices)`.

FAISS index type
----------------
We use `IndexFlatIP` (inner-product / cosine on L2-normalised vectors)
which is *exact* brute-force search.  For < 100 k images this is fast
enough on CPU; for larger corpora you'd switch to `IndexIVFFlat` or
`IndexHNSWFlat`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Lock

import faiss
import numpy as np

from app.config import settings
from app.models import ImageMetadata

logger = logging.getLogger(__name__)


class VectorStore:
    """Thread-safe FAISS index with JSON metadata sidecar."""

    def __init__(self, dim: int | None = None):
        self._lock = Lock()
        self._dim = dim
        self._index: faiss.Index | None = None
        self._metadata: list[dict] = []  # list[ImageMetadata.dict()]

        # Eagerly try to restore a persisted index
        self._index_path = settings.storage_dir / settings.faiss_index_file
        self._meta_path = settings.storage_dir / settings.metadata_file

        if self._index_path.exists() and self._meta_path.exists():
            self.load()

    # ── Properties ──────────────────────────────────────────────────

    @property
    def size(self) -> int:
        return self._index.ntotal if self._index else 0

    @property
    def metadata(self) -> list[dict]:
        return list(self._metadata)

    # ── Building the index ──────────────────────────────────────────

    def build(self, embeddings: np.ndarray,
              metadata_list: list[ImageMetadata]) -> None:
        """Create a brand-new index from scratch.

        Parameters
        ----------
        embeddings : (N, dim) float32 array, L2-normalised.
        metadata_list : N metadata records, one per row.
        """
        n, dim = embeddings.shape
        assert len(metadata_list) == n, "embeddings / metadata count mismatch"

        with self._lock:
            self._dim = dim
            # Inner-product on unit vectors == cosine similarity
            self._index = faiss.IndexFlatIP(dim)
            self._index.add(embeddings)
            self._metadata = [m.model_dump() for m in metadata_list]

        logger.info("Built FAISS index: %d vectors, dim=%d", n, dim)
        self.save()

    def add(self, embedding: np.ndarray, meta: ImageMetadata) -> None:
        """Incrementally add a single vector + metadata."""
        if self._index is None:
            dim = embedding.shape[0]
            self._dim = dim
            self._index = faiss.IndexFlatIP(dim)

        with self._lock:
            vec = embedding.reshape(1, -1).astype(np.float32)
            self._index.add(vec)
            meta.embedding_index = self._index.ntotal - 1
            self._metadata.append(meta.model_dump())

    # ── Searching ───────────────────────────────────────────────────

    def search(self, query_vec: np.ndarray,
               top_k: int | None = None) -> list[dict]:
        """Return the top-k nearest neighbours.

        Each result dict contains all metadata fields plus:
            `similarity_score` – cosine similarity (float, 0–1).
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("search() called on empty index")
            return []

        k = min(top_k or settings.top_k, self._index.ntotal)
        query = query_vec.reshape(1, -1).astype(np.float32)

        with self._lock:
            distances, indices = self._index.search(query, k)

        results: list[dict] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue  # FAISS sentinel for "not found"
            meta = dict(self._metadata[idx])
            meta["similarity_score"] = float(dist)
            results.append(meta)

        return results

    # ── Persistence ─────────────────────────────────────────────────

    def save(self) -> None:
        """Write index + metadata to disk."""
        settings.storage_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            faiss.write_index(self._index, str(self._index_path))
            self._meta_path.write_text(
                json.dumps(self._metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        logger.info("Saved index (%d vectors) → %s", self.size, self._index_path)

    def load(self) -> None:
        """Restore index + metadata from disk."""
        with self._lock:
            self._index = faiss.read_index(str(self._index_path))
            self._metadata = json.loads(
                self._meta_path.read_text(encoding="utf-8")
            )
            self._dim = self._index.d

        logger.info("Loaded index: %d vectors, dim=%d", self.size, self._dim)

    def reset(self) -> None:
        """Wipe the index (useful during re-ingestion)."""
        with self._lock:
            if self._dim:
                self._index = faiss.IndexFlatIP(self._dim)
            else:
                self._index = None
            self._metadata = []
        logger.info("Index reset")
