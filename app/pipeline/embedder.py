"""
Embedder: wraps sentence-transformers/all-MiniLM-L6-v2.

This model produces 384-dimensional dense vectors. It's fast enough to run
on CPU and good enough for most RAG tasks. Cached as a module-level singleton
so models are only loaded once.
"""

from functools import lru_cache

from loguru import logger
from sentence_transformers import SentenceTransformer

from app.config import settings

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dimension


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Return a cached SentenceTransformer instance."""
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    model = SentenceTransformer(settings.embedding_model)
    logger.info("Embedding model loaded.")
    return model
