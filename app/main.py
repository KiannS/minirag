import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api import ingest, query, eval as eval_router
from app.pipeline.embedder import get_embedder
from app.pipeline.retriever import get_retriever
from app.pipeline.reranker import get_reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up models on startup so first request isn't slow."""
    logger.info("Starting MiniRAG — warming up models...")
    os.makedirs("uploads", exist_ok=True)

    try:
        get_embedder()
        logger.info("✓ Embedder ready")
    except Exception as e:
        logger.warning(f"Embedder warm-up failed: {e}")

    try:
        get_reranker()
        logger.info("✓ Reranker ready")
    except Exception as e:
        logger.warning(f"Reranker warm-up failed: {e}")

    try:
        get_retriever()
        logger.info("✓ Qdrant connection ready")
    except Exception as e:
        logger.warning(f"Qdrant warm-up failed (is Docker running?): {e}")

    logger.info("MiniRAG is ready.")
    yield
    logger.info("Shutting down MiniRAG.")


app = FastAPI(
    title="MiniRAG",
    description="A minimal RAG pipeline: PDF ingestion, vector search, reranking, and LLM answers with citations.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest.router, prefix="/ingest", tags=["Ingestion"])
app.include_router(query.router, prefix="/query", tags=["Query"])
app.include_router(eval_router.router, prefix="/eval", tags=["Evaluation"])


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "MiniRAG is running. See /docs for the API."}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}
