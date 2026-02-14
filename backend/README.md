# Jewelry Recommender — Backend

Multimodal RAG-based jewelry recommendation system powered by **CLIP** embeddings, **FAISS** vector search, and metadata-aware reranking.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        FastAPI Server                            │
│                                                                  │
│  POST /recommend/text  ──┐                                       │
│  POST /recommend/image ──┤     ┌────────────┐                    │
│  POST /admin/ingest ─────┤ ──▶ │  Services  │                    │
│  GET  /health ───────────┤     └─────┬──────┘                    │
│  GET  /images/{name} ────┘           │                           │
│                              ┌───────▼──────────────────────┐    │
│                              │  CLIPService                 │    │
│                              │  • encode_image()            │    │
│                              │  • encode_text()             │    │
│                              │  • zero_shot_classify()      │    │
│                              └───────┬──────────────────────┘    │
│                              ┌───────▼──────────────────────┐    │
│                              │  MetadataService             │    │
│                              │  • generate_tags()           │    │
│                              │  • extract_query_concepts()  │    │
│                              └───────┬──────────────────────┘    │
│                              ┌───────▼──────────────────────┐    │
│                              │  VectorStore (FAISS)         │    │
│                              │  • build() / add() / search()│    │
│                              │  • save() / load()           │    │
│                              └───────┬──────────────────────┘    │
│                              ┌───────▼──────────────────────┐    │
│                              │  Reranker                    │    │
│                              │  α·cosine + (1-α)·sem_overlap│    │
│                              └──────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

## Folder structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── config.py              # Settings (paths, model, weights)
│   ├── main.py                # FastAPI app + lifespan
│   ├── models.py              # Pydantic schemas
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py          # POST /recommend/text, /image, etc.
│   └── services/
│       ├── __init__.py
│       ├── clip_service.py    # CLIP model wrapper
│       ├── metadata_service.py# Zero-shot tag generation
│       ├── vector_store.py    # FAISS index + metadata persistence
│       ├── ingestion.py       # Batch image ingestion pipeline
│       ├── search.py          # Text & image search pipelines
│       └── reranker.py        # Cosine + semantic reranking
├── data/
│   └── images/                # Put your jewelry images here
├── storage/                   # Auto-created: FAISS index + metadata JSON
├── scripts/
│   └── ingest.py              # CLI ingestion script
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Create environment
cd backend
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add images
#    Copy your jewelry .jpg/.png files into  data/images/

# 4. Run the server (auto-ingests on first launch)
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# OR ingest manually first, then run:
python -m scripts.ingest
uvicorn app.main:app --reload
```

## API

| Method | Endpoint           | Body                              | Returns                      |
| ------ | ------------------ | --------------------------------- | ---------------------------- |
| POST   | `/recommend/text`  | `{ "query": "gold floral ring" }` | `SearchResponse`             |
| POST   | `/recommend/image` | `multipart/form-data` (`file`)    | `SearchResponse`             |
| POST   | `/admin/ingest`    | —                                 | `{ status, images_indexed }` |
| GET    | `/health`          | —                                 | `{ status, index_size }`     |
| GET    | `/images/{name}`   | —                                 | static image file            |

## How it works

### CLIP joint embedding space

CLIP maps images and text into the **same** 512-dimensional vector space via contrastive training on 400M (image, text) pairs. Cosine similarity between an image vector and a text vector directly measures semantic relevance — no captioning model needed.

### Auto-generated semantic metadata

We exploit CLIP's zero-shot classification: each image is scored against a curated vocabulary of jewelry labels (`gold jewelry`, `vintage jewelry`, `floral design`, `ring`, etc.). Labels above a confidence threshold become the image's semantic tags. No manual annotation required.

### Why reranking helps

Pure vector search captures holistic visual similarity but can miss fine-grained concepts. The reranker adds a symbolic signal:

```
final_score = α · cosine_similarity + (1 − α) · semantic_overlap
```

This boosts images whose metadata tags overlap with the user's query concepts, improving precision without sacrificing recall.

## Configuration

All settings in `app/config.py` can be overridden via environment variables prefixed with `JR_`:

```bash
JR_CLIP_MODEL_NAME=openai/clip-vit-large-patch14  # higher quality
JR_WEIGHT_SIMILARITY=0.6     # less weight on cosine, more on metadata
JR_TOP_K=30                  # more FAISS candidates before reranking
```
