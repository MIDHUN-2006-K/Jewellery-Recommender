"""
Reranking Module
================

WHY RERANKING IMPROVES RETRIEVAL QUALITY
-----------------------------------------

Vector search (FAISS cosine similarity) is excellent at capturing
*holistic visual similarity* but can miss fine-grained semantic
signals.  For example:

  • A user searches for "gold floral ring".
  • FAISS returns 20 candidates – most are rings, but some are
    necklaces that happen to have similar colour distributions.
  • Pure cosine ranking has no way to distinguish "ring" from
    "necklace" at the concept level.

The reranker adds a **semantic overlap** signal derived from the
auto-generated metadata tags:

    final_score = α · cosine_similarity + (1 − α) · semantic_overlap

where `semantic_overlap` measures how many of the query's concepts
appear in the item's metadata tags.

This two-stage approach (retrieve → rerank) is standard in
production search systems (e.g. Google, Amazon, Spotify) because:

  1. The first stage (FAISS) is fast O(log N) and narrows the
     candidate set.
  2. The second stage (reranker) is expensive but only operates on
     the small candidate set, so it can afford richer features.
  3. Combining complementary signals (geometric + symbolic) provably
     improves recall@k and precision@k vs. either signal alone.
"""

from __future__ import annotations

import logging
from app.config import settings

logger = logging.getLogger(__name__)


def compute_semantic_overlap(
    query_concepts: list[str],
    item_tags: list[str],
) -> float:
    """Jaccard-style overlap between query concepts and item tags.

    Returns a score in [0, 1].  We normalise by the number of query
    concepts so that longer queries aren't penalised.
    """
    if not query_concepts:
        return 0.0

    query_set = {c.lower() for c in query_concepts}
    tag_set = {t.lower() for t in item_tags}

    # Count how many query concepts are *contained in* any tag
    # (substring match, e.g. "gold" matches "gold jewelry")
    hits = sum(
        1 for concept in query_set
        if any(concept in tag for tag in tag_set)
           or any(tag in concept for tag in tag_set)
    )

    return hits / len(query_set)


def rerank(
    candidates: list[dict],
    query_concepts: list[str],
    alpha: float | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """Re-score and re-sort candidate results.

    Parameters
    ----------
    candidates : list of dicts, each must have ``similarity_score``
        and ``tags`` keys (as produced by ``VectorStore.search``).
    query_concepts : concepts extracted from the user query.
    alpha : weight for cosine similarity (default from config).
    top_k : how many results to return (default from config).

    Returns
    -------
    Sorted list of result dicts with added ``score`` and
    ``explanation`` fields.
    """
    if alpha is None:
        alpha = settings.weight_similarity
    if top_k is None:
        top_k = settings.final_k

    scored: list[dict] = []

    for cand in candidates:
        sim = cand.get("similarity_score", 0.0)
        tags = cand.get("tags", [])

        sem_overlap = compute_semantic_overlap(query_concepts, tags)

        # Weighted combination
        final = alpha * sim + (1 - alpha) * sem_overlap

        # Build human-readable explanation
        matched_tags = [
            tag for tag in tags
            if any(c.lower() in tag.lower() or tag.lower() in c.lower()
                   for c in query_concepts)
        ]
        explanation_parts: list[str] = []
        if matched_tags:
            explanation_parts.append(f"Matched: {', '.join(matched_tags)}")
        explanation_parts.append(f"Visual similarity: {sim:.0%}")
        if sem_overlap > 0:
            explanation_parts.append(f"Semantic overlap: {sem_overlap:.0%}")

        result = dict(cand)
        result["score"] = round(float(final), 4)
        result["semantic_overlap"] = round(float(sem_overlap), 4)
        result["explanation"] = " · ".join(explanation_parts)

        scored.append(result)

    # Sort by final score descending
    scored.sort(key=lambda r: r["score"], reverse=True)

    logger.debug(
        "Reranked %d → %d candidates (α=%.2f)",
        len(candidates), min(top_k, len(scored)), alpha,
    )

    return scored[:top_k]
