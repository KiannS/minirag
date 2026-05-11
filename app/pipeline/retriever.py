"""
Retriever: thin wrapper around Qdrant for upsert and search.

Manages collection creation, vector upsert, and similarity search.
Cached as a module-level singleton.
"""

import uuid
from functools import lru_cache
from typing import Any, Optional

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings
from app.pipeline.embedder import EMBEDDING_DIM


class Retriever:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection
        self._ensure_collection()

    def _ensure_collection(self):
        """Create the Qdrant collection if it doesn't exist."""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection not in existing:
            logger.info(f"Creating Qdrant collection: {self.collection}")
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=qmodels.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=qmodels.Distance.COSINE,
                ),
            )
        else:
            logger.info(f"Using existing Qdrant collection: {self.collection}")

    def upsert(
        self,
        chunks: list[str],
        vectors: list[list[float]],
        metadata: list[dict[str, Any]],
    ):
        """Insert or update chunks + vectors into Qdrant."""
        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"text": chunk, **meta},
            )
            for chunk, vector, meta in zip(chunks, vectors, metadata)
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        logger.info(f"Upserted {len(points)} points into {self.collection}")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filter_payload: Optional[dict] = None,
    ) -> list[dict]:
        """
        Search for the most similar chunks.

        Args:
            query_vector: Query embedding
            top_k: Number of results to return
            filter_payload: Optional key-value filter on payload fields

        Returns:
            List of dicts with keys: text, score, filename, chunk_index, chunk_strategy
        """
        query_filter = None
        if filter_payload:
            must = [
                qmodels.FieldCondition(
                    key=k, match=qmodels.MatchValue(value=v)
                )
                for k, v in filter_payload.items()
            ]
            query_filter = qmodels.Filter(must=must)

        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            {
                "text": r.payload.get("text", ""),
                "score": r.score,
                "filename": r.payload.get("filename", "unknown"),
                "chunk_index": r.payload.get("chunk_index", -1),
                "chunk_strategy": r.payload.get("chunk_strategy", "unknown"),
                "doc_id": r.payload.get("doc_id", ""),
            }
            for r in results
        ]

    def count(self) -> int:
        """Return the total number of points in the collection."""
        return self.client.count(collection_name=self.collection).count


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Return a cached Retriever instance connected to Qdrant."""
    logger.info(f"Connecting to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}")
    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    return Retriever(client, settings.qdrant_collection)
