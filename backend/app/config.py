"""
Configuration settings for the Jewelry Recommender backend.

All paths, model parameters, and tuning knobs live here so the rest
of the codebase stays free of magic strings.
"""

from pathlib import Path
from pydantic_settings import BaseSettings


# ── Resolve project root relative to this file ──────────────────────
_FILE_DIR = Path(__file__).resolve().parent          # backend/app/
_BACKEND_ROOT = _FILE_DIR.parent                     # backend/


class Settings(BaseSettings):
    """Centralised, env-overridable application settings."""

    # ── Paths ────────────────────────────────────────────────────────
    image_dir: Path = Path(r"c:\Users\midhu\Downloads\Jewellery_Data")
    storage_dir: Path = _BACKEND_ROOT / "storage"

    # ── CLIP model ───────────────────────────────────────────────────
    # HuggingFace model id; "openai/clip-vit-base-patch32" is a solid
    # balance of speed vs. quality.  Swap for "openai/clip-vit-large-patch14"
    # if you want higher fidelity at the cost of ~3x more VRAM.
    clip_model_name: str = "openai/clip-vit-base-patch32"

    # ── FAISS ────────────────────────────────────────────────────────
    faiss_index_file: str = "jewelry.index"
    metadata_file: str = "metadata.json"

    # ── Search defaults ──────────────────────────────────────────────
    top_k: int = 20           # candidates pulled from FAISS
    final_k: int = 10         # results returned after reranking

    # ── Reranking weights ────────────────────────────────────────────
    # final_score = w_sim * cosine_sim  +  w_meta * semantic_overlap
    weight_similarity: float = 0.70
    weight_metadata: float = 0.30

    # ── Semantic metadata vocabulary ─────────────────────────────────
    # Jewelry-domain tags that CLIP will score each image against.
    # Extend freely - CLIP is zero-shot, so new labels cost nothing.
    semantic_labels: list[str] = [
        # --- materials ---
        "gold jewelry", "silver jewelry", "rose gold jewelry",
        "platinum jewelry", "diamond jewelry", "pearl jewelry",
        "gemstone jewelry", "ruby jewelry", "emerald jewelry",
        "sapphire jewelry", "crystal jewelry",
        # --- types ---
        "ring", "necklace", "pendant", "choker", "bracelet",
        "earring", "bangle", "chain",
        # --- styles ---
        "vintage jewelry", "modern jewelry", "minimalist jewelry",
        "bohemian jewelry", "luxury jewelry", "statement jewelry",
        "delicate jewelry", "ornate jewelry", "art deco jewelry",
        # --- motifs / patterns ---
        "floral design", "geometric design", "filigree design",
        "heart shaped", "solitaire setting", "halo setting",
        "cluster setting", "pave setting",
        # --- occasions ---
        "wedding jewelry", "engagement ring", "bridal jewelry",
        "everyday jewelry", "cocktail jewelry", "formal jewelry",
    ]

    # Minimum confidence to assign a label to an image (0-1).
    metadata_confidence_threshold: float = 0.15

    # ── Server ───────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    class Config:
        env_prefix = "JR_"        # override any setting via JR_<NAME>
        env_file = ".env"


# Singleton used across the app
settings = Settings()
