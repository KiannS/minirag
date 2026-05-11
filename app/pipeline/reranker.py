"""
Cross-encoder reranker: takes a query + candidate passages and produces
a fine-grained relevance score for each pair.

Unlike the bi-encoder embedder (which encodes query and passage independently),
the cross-encoder sees both together — giving much better relevance scores
at the cost of being O(n) vs O(1) at inference time.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
Input: (query, passage) pairs
Output: relevance scores (higher = more relevant)
"""

from functools import lru_cache

from loguru import logger
from sentence_transformers import CrossEncoder

from app.config import settings


class Reranker:
    def __init__(self, model: CrossEncoder):
        self.model = model

    def rerank(
        self, query: str, passages: list[str], top_k: int = 3
    ) -> list[tuple[int, float]]:
        """
        Rerank passages by cross-encoder relevance score.

        Args:
            query: The user's question
            passages: List of candidate passages to rerank
            top_k: How many top passages to return

        Returns:
            List of (original_index, score) tuples, sorted by score descending
        """
        if not passages:
            return []

        pairs = [[query, p] for p in passages]
        scores = self.model.predict(pairs)

        # Sort by score descending, return (index, score) pairs
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    """Return a cached Reranker instance."""
    logger.info(f"Loading reranker model: {settings.reranker_model}")
    model = CrossEncoder(settings.reranker_model, max_length=512)
    logger.info("Reranker model loaded.")
    return Reranker(model)
