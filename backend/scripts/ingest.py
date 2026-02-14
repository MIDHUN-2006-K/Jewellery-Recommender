"""
CLI script to run the image ingestion pipeline standalone.

Usage
-----
    cd backend
    python -m scripts.ingest            # uses default image_dir
    python -m scripts.ingest /path/to/images   # custom path
"""

from __future__ import annotations

import sys
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

# Allow running from the backend directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.clip_service import CLIPService
from app.services.metadata_service import MetadataService
from app.services.vector_store import VectorStore
from app.services.ingestion import run_ingestion


def main():
    image_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None

    clip_svc = CLIPService()
    meta_svc = MetadataService(clip_svc)
    store = VectorStore(dim=clip_svc.embed_dim)

    count = run_ingestion(clip_svc, meta_svc, store, image_dir=image_dir)
    print(f"\n✓ Ingested {count} images.  Index saved to storage/.")


if __name__ == "__main__":
    main()
