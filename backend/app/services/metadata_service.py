"""
Semantic Metadata Generation Service
=====================================

HOW SEMANTIC METADATA IS DERIVED FROM EMBEDDINGS
-------------------------------------------------

CLIP lives in a *joint* vision-language space: any image and any snippet
of text can be compared directly via cosine similarity.  We exploit this
with **zero-shot classification**:

  1. We define a vocabulary of jewelry-domain labels (settings.semantic_labels):
     "gold jewelry", "vintage jewelry", "floral design", "ring", etc.

  2. For each image we compute  cos_sim(image_emb, label_emb)  for every
     label.  CLIP's contrastive logits + softmax give calibrated
     probabilities.

  3. Labels whose probability exceeds a confidence threshold are kept as
     **semantic tags** for that image.

This means:
  • No manual annotation is ever needed.
  • Adding a new concept (e.g. "tennis bracelet") is a one-line config
    change — re-run ingestion and the new tag is picked up automatically.
  • The tags are grounded in the same embedding space used for retrieval,
    so they are semantically consistent with the vector search results.

These tags serve two purposes at query time:
  a) They provide human-readable explanations ("Matched: gold, floral,
     ring") shown in the UI.
  b) They power the **semantic overlap** component of the reranker,
     boosting results whose metadata matches the user's intent.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

from PIL import Image

from app.config import settings
from app.services.clip_service import CLIPService

logger = logging.getLogger(__name__)


class MetadataService:
    """Generate semantic tags for jewelry images using CLIP zero-shot."""

    def __init__(self, clip_service: CLIPService):
        self._clip = clip_service
        self._labels = settings.semantic_labels
        self._threshold = settings.metadata_confidence_threshold

    def generate_tags(
        self,
        image_source: Union[Path, bytes, Image.Image],
    ) -> dict:
        """Return structured metadata for a single image.

        Returns
        -------
        dict with keys:
            tags      – list[str]  of high-confidence semantic labels
            scores    – dict[str, float]  full label→probability map
            category  – str  best-guess category ("Ring", "Necklace", …)
        """
        # Run zero-shot classification against our jewelry vocabulary
        label_scores: dict[str, float] = self._clip.zero_shot_classify(
            image_source, self._labels
        )

        # Keep labels above threshold
        tags = [
            label for label, prob in label_scores.items()
            if prob >= self._threshold
        ]

        # Sort by confidence (highest first) for nicer display
        tags.sort(key=lambda t: label_scores[t], reverse=True)

        # Derive a coarse category from the tags
        category = self._infer_category(tags)

        return {
            "tags": tags,
            "scores": label_scores,
            "category": category,
        }

    @staticmethod
    def _infer_category(tags: list[str]) -> str:
        """Pick the most specific type tag as the item category."""
        type_keywords = {
            "ring": "Ring",
            "necklace": "Necklace",
            "pendant": "Pendant",
            "choker": "Choker",
            "bracelet": "Bracelet",
            "earring": "Earring",
            "bangle": "Bangle",
            "chain": "Chain",
            "engagement ring": "Engagement Ring",
        }
        for tag in tags:
            tag_lower = tag.lower()
            for keyword, category in type_keywords.items():
                if keyword in tag_lower:
                    return category
        return "Jewelry"

    def extract_query_concepts(self, query: str) -> list[str]:
        """Parse a user's text query into concept tokens that can be
        compared against stored metadata tags.

        We match every semantic label that appears (as a substring) in
        the query, then add the raw query words as fallback concepts.
        """
        query_lower = query.lower()
        # Direct label matches
        matched = [
            label for label in self._labels
            if label.lower() in query_lower
        ]
        # Individual words as fallback concepts
        words = [w.strip() for w in query_lower.split() if len(w.strip()) > 2]
        # Combine, deduplicate, preserve order
        seen: set[str] = set()
        concepts: list[str] = []
        for item in matched + words:
            normed = item.lower()
            if normed not in seen:
                seen.add(normed)
                concepts.append(normed)
        return concepts
