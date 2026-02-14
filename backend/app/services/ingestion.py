"""
Image Ingestion Pipeline
========================

Scans the configured image directory, encodes every image with CLIP,
generates semantic metadata via zero-shot classification, and stores
everything in the FAISS vector store.

Pipeline steps
--------------
  1. Discover all image files (jpg/jpeg/png/webp) in `settings.image_dir`.
  2. For each image:
       a) Encode with CLIP → 512-d normalised embedding.
       b) Run zero-shot classification → semantic tags + category.
  3. Batch-add all embeddings + metadata to FAISS.
  4. Persist index + metadata JSON to disk.

The pipeline is idempotent: re-running it rebuilds the index from
scratch, so you can freely add/remove images and re-ingest.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from app.config import settings
from app.models import ImageMetadata
from app.services.clip_service import CLIPService
from app.services.metadata_service import MetadataService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Supported image extensions
_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def discover_images(image_dir: Path | None = None) -> list[Path]:
    """Return sorted list of image paths in the dataset directory.

    Scans recursively so images inside subfolders (e.g. ring/, necklace/)
    are picked up automatically.
    """
    root = image_dir or settings.image_dir
    if not root.exists():
        logger.warning("Image directory does not exist: %s", root)
        return []
    images = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in _EXTENSIONS
    )
    logger.info("Discovered %d images in %s", len(images), root)
    return images


def run_ingestion(
    clip_service: CLIPService,
    metadata_service: MetadataService,
    vector_store: VectorStore,
    image_dir: Path | None = None,
    batch_size: int = 32,
) -> int:
    """Execute the full ingestion pipeline.

    Returns the number of images successfully ingested.
    """
    t0 = time.perf_counter()
    image_paths = discover_images(image_dir)
    if not image_paths:
        logger.warning("No images to ingest – aborting.")
        return 0

    # ── Step 1: Batch-encode all images ─────────────────────────────
    logger.info("Encoding %d images …", len(image_paths))
    embeddings = clip_service.encode_images_batch(image_paths, batch_size=batch_size)
    logger.info("Embeddings shape: %s", embeddings.shape)

    # ── Step 2: Generate metadata for each image ────────────────────
    logger.info("Generating semantic metadata …")
    metadata_list: list[ImageMetadata] = []

    root = (image_dir or settings.image_dir).resolve()

    for idx, img_path in enumerate(image_paths):
        # Store path relative to image_dir (e.g. "ring/ring_001.jpg")
        rel_path = img_path.relative_to(root).as_posix()

        try:
            meta_info = metadata_service.generate_tags(img_path)
            meta = ImageMetadata(
                filename=rel_path,
                tags=meta_info["tags"],
                category=meta_info["category"],
                embedding_index=idx,
            )
            metadata_list.append(meta)
        except Exception:
            logger.exception("Failed to generate metadata for %s – using defaults", rel_path)
            metadata_list.append(
                ImageMetadata(
                    filename=rel_path,
                    tags=[],
                    category="Jewelry",
                    embedding_index=idx,
                )
            )

        if (idx + 1) % 50 == 0:
            logger.info("  metadata %d / %d", idx + 1, len(image_paths))

    # ── Step 3: Build FAISS index ───────────────────────────────────
    vector_store.build(embeddings, metadata_list)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Ingestion complete: %d images indexed in %.1f s (%.1f img/s)",
        len(image_paths), elapsed, len(image_paths) / elapsed,
    )
    return len(image_paths)
