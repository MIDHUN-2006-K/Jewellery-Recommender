"""
CLIP Embedding Service
======================

Wraps OpenAI's CLIP model (via HuggingFace transformers) to produce
normalised embeddings for **both images and text** in the same
512-dimensional vector space.

WHY CLIP?
---------
CLIP (Contrastive Language-Image Pre-training) is trained on 400 M
(image, text) pairs with a contrastive objective: the model learns to
map an image and its textual description to *nearby* vectors, while
pushing unrelated pairs apart.  This creates a **joint vision-language
embedding space** where:

  • An image of a gold floral ring  →  vector close to the text
    "gold floral ring"
  • cosine_similarity(image_vec, text_vec) directly measures
    semantic relevance

Because both modalities share the same space we can:
  1.  Store image embeddings in FAISS.
  2.  Encode a user's text query with the *same* model.
  3.  Nearest-neighbour search returns visually+semantically similar
      images – no separate captioning model required.

We also exploit CLIP's zero-shot classification ability to generate
semantic metadata (see metadata_service.py).
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizerFast

from app.config import settings

logger = logging.getLogger(__name__)


class CLIPService:
    """Singleton-style wrapper around a HuggingFace CLIP model.

    Usage
    -----
    >>> svc = CLIPService()
    >>> vec = svc.encode_image(Path("ring.jpg"))   # shape (512,)
    >>> vec = svc.encode_text("gold floral ring")  # shape (512,)
    """

    def __init__(self, model_name: str | None = None):
        self._model_name = model_name or settings.clip_model_name
        self._device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        logger.info("Loading CLIP model '%s' on %s …", self._model_name, self._device)

        self._model: CLIPModel = CLIPModel.from_pretrained(self._model_name).to(self._device)
        self._processor: CLIPProcessor = CLIPProcessor.from_pretrained(self._model_name)
        self._tokenizer: CLIPTokenizerFast = CLIPTokenizerFast.from_pretrained(self._model_name)

        self._model.eval()
        self._embed_dim: int = self._model.config.projection_dim
        logger.info("CLIP ready – embedding dim = %d", self._embed_dim)

    # ── Properties ──────────────────────────────────────────────────────

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    # ── Image encoding ──────────────────────────────────────────────────

    def _load_image(self, source: Union[Path, bytes, BytesIO, Image.Image]) -> Image.Image:
        """Accept multiple image input formats and return a PIL Image."""
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, (bytes, BytesIO)):
            return Image.open(BytesIO(source) if isinstance(source, bytes) else source).convert("RGB")
        return Image.open(source).convert("RGB")

    def _extract_embedding(self, output) -> torch.Tensor:
        """Extract the projected embedding tensor from model output.

        Transformers v5+ returns BaseModelOutputWithPooling from
        get_image_features / get_text_features instead of a raw tensor.
        """
        if isinstance(output, torch.Tensor):
            return output
        # v5+: projected embedding lives in pooler_output
        return output.pooler_output

    @torch.no_grad()
    def encode_image(self, source: Union[Path, bytes, BytesIO, Image.Image]) -> np.ndarray:
        """Return L2-normalised embedding of shape ``(embed_dim,)``."""
        image = self._load_image(source)
        inputs = self._processor(images=image, return_tensors="pt").to(self._device)
        raw = self._model.get_image_features(pixel_values=inputs["pixel_values"])
        emb = self._extract_embedding(raw)
        emb = emb / emb.norm(dim=-1, keepdim=True)              # L2 normalise
        return emb.cpu().numpy().flatten().astype(np.float32)

    @torch.no_grad()
    def encode_images_batch(self, sources: list[Union[Path, bytes]],
                            batch_size: int = 32) -> np.ndarray:
        """Encode many images efficiently in batches.

        Returns array of shape ``(N, embed_dim)`` with L2-normalised rows.
        """
        all_embs: list[np.ndarray] = []
        for start in range(0, len(sources), batch_size):
            batch = sources[start:start + batch_size]
            images = [self._load_image(s) for s in batch]
            inputs = self._processor(images=images, return_tensors="pt").to(self._device)
            # Only pass pixel_values to get_image_features (not text keys)
            raw = self._model.get_image_features(pixel_values=inputs["pixel_values"])
            emb = self._extract_embedding(raw)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            all_embs.append(emb.cpu().numpy().astype(np.float32))
            logger.debug("Encoded batch %d-%d / %d",
                         start, start + len(batch), len(sources))
        return np.vstack(all_embs)

    # ── Text encoding ───────────────────────────────────────────────────

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        """Return L2-normalised embedding of shape ``(embed_dim,)``."""
        inputs = self._tokenizer(text, return_tensors="pt",
                                 padding=True, truncation=True,
                                 max_length=77).to(self._device)
        raw = self._model.get_text_features(**inputs)
        emb = self._extract_embedding(raw)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().flatten().astype(np.float32)

    @torch.no_grad()
    def encode_texts_batch(self, texts: list[str],
                           batch_size: int = 64) -> np.ndarray:
        """Encode many texts, returning ``(N, embed_dim)``."""
        all_embs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = self._tokenizer(batch, return_tensors="pt",
                                     padding=True, truncation=True,
                                     max_length=77).to(self._device)
            raw = self._model.get_text_features(**inputs)
            emb = self._extract_embedding(raw)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            all_embs.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(all_embs)

    # ── Zero-shot classification ────────────────────────────────────────

    @torch.no_grad()
    def zero_shot_classify(self, image: Union[Path, bytes, Image.Image],
                           candidate_labels: list[str]) -> dict[str, float]:
        """Score an image against a list of candidate text labels.

        Returns a dict  ``{label: probability}``  using CLIP's built-in
        contrastive logits  –  essentially free zero-shot classification.

        This is how we auto-generate semantic metadata without needing
        any labelled training data.
        """
        pil_image = self._load_image(image)
        inputs = self._processor(
            text=candidate_labels,
            images=pil_image,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self._device)

        outputs = self._model(**inputs)
        # logits_per_image shape: (1, num_labels)
        logits = outputs.logits_per_image.softmax(dim=-1).cpu().numpy().flatten()
        return {label: float(prob) for label, prob in zip(candidate_labels, logits)}
