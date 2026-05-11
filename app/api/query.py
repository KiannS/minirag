import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from app.config import settings
from app.llm.client import get_llm_client
from app.pipeline.embedder import get_embedder
from app.pipeline.reranker import get_reranker
from app.pipeline.retriever import get_retriever

router = APIRouter()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="The question to answer")
    chunk_strategy: Optional[Literal["fixed_size", "recursive", "semantic"]] = Field(
        default=None,
        description="Filter to chunks from a specific strategy. None = all chunks.",
    )
    top_k: int = Field(default=settings.top_k_rerank, ge=1, le=10)


class Citation(BaseModel):
    chunk_index: int
    filename: str
    text: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    latency_ms: float


@router.post("", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Ask a question. Returns an answer with source citations.

    The pipeline:
    1. Embed the question
    2. Retrieve top-K chunks from Qdrant (optionally filtered by chunk strategy)
    3. Rerank with a cross-encoder
    4. Send top chunks + question to the LLM
    5. Return answer + citations
    """
    t0 = time.perf_counter()

    try:
        # 1. Embed query
        embedder = get_embedder()
        query_vector = embedder.encode([req.question])[0].tolist()

        # 2. Retrieve from Qdrant
        retriever = get_retriever()
        filter_payload = (
            {"chunk_strategy": req.chunk_strategy} if req.chunk_strategy else None
        )
        hits = retriever.search(
            query_vector=query_vector,
            top_k=settings.top_k_retrieval,
            filter_payload=filter_payload,
        )

        if not hits:
            raise HTTPException(
                status_code=404,
                detail="No relevant chunks found. Have you ingested any PDFs?",
            )

        # 3. Rerank
        reranker = get_reranker()
        reranked = reranker.rerank(
            query=req.question,
            passages=[h["text"] for h in hits],
            top_k=req.top_k,
        )
        # Map reranked indices back to full hit metadata
        top_hits = [hits[i] for i, _ in reranked]
        top_scores = [score for _, score in reranked]

        # 4. Build context for LLM
        context_blocks = []
        for idx, (hit, score) in enumerate(zip(top_hits, top_scores)):
            context_blocks.append(f"[{idx+1}] (from {hit['filename']}):\n{hit['text']}")
        context = "\n\n---\n\n".join(context_blocks)

        # 5. Generate answer
        llm = get_llm_client()
        prompt = _build_prompt(req.question, context)
        answer = llm.generate(prompt)

        # 6. Build citations
        citations = [
            Citation(
                chunk_index=hit["chunk_index"],
                filename=hit["filename"],
                text=hit["text"][:300] + ("..." if len(hit["text"]) > 300 else ""),
                score=round(score, 4),
            )
            for hit, score in zip(top_hits, top_scores)
        ]

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Query answered in {latency_ms:.0f}ms | citations: {len(citations)}"
        )

        return QueryResponse(
            question=req.question,
            answer=answer,
            citations=citations,
            latency_ms=round(latency_ms, 1),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _build_prompt(question: str, context: str) -> str:
    return f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
If the context doesn't contain enough information, say so honestly.
Cite the source numbers (e.g. [1], [2]) when you use information from them.

Context:
{context}

Question: {question}

Answer:"""
