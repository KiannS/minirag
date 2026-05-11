import hashlib
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from loguru import logger
from pydantic import BaseModel

from app.pipeline.chunking.fixed_size import fixed_size_chunk
from app.pipeline.chunking.recursive import recursive_chunk
from app.pipeline.chunking.semantic import semantic_chunk
from app.pipeline.embedder import get_embedder
from app.pipeline.retriever import get_retriever
from app.config import settings

router = APIRouter()

# In-memory job tracker (swap for Redis/DB in production)
_jobs: dict[str, dict] = {}


class IngestStatus(BaseModel):
    job_id: str
    status: str
    filename: str
    chunk_strategy: str
    num_chunks: Optional[int] = None
    error: Optional[str] = None


def _parse_pdf(path: Path) -> str:
    """Extract raw text from a PDF file."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(f"[Page {i+1}]\n{text}")
    return "\n\n".join(pages)


def _chunk(text: str, strategy: str) -> list[str]:
    if strategy == "fixed_size":
        return fixed_size_chunk(text, settings.chunk_size, settings.chunk_overlap)
    elif strategy == "recursive":
        return recursive_chunk(text, settings.chunk_size, settings.chunk_overlap)
    elif strategy == "semantic":
        return semantic_chunk(text)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


@router.post("", response_model=IngestStatus)
async def ingest_pdf(
    file: UploadFile = File(...),
    chunk_strategy: Literal["fixed_size", "recursive", "semantic"] = Form(
        default="recursive"
    ),
):
    """
    Upload a PDF and ingest it into the vector store.

    - **file**: PDF file to ingest
    - **chunk_strategy**: How to split the document (`fixed_size`, `recursive`, `semantic`)
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": "processing",
        "filename": file.filename,
        "chunk_strategy": chunk_strategy,
        "num_chunks": None,
        "error": None,
    }

    # Save upload
    upload_dir = Path("uploads")
    upload_dir.mkdir(exist_ok=True)
    save_path = upload_dir / f"{job_id}_{file.filename}"

    try:
        contents = await file.read()
        save_path.write_bytes(contents)
        doc_id = hashlib.md5(contents).hexdigest()

        logger.info(f"[{job_id}] Parsing PDF: {file.filename}")
        text = _parse_pdf(save_path)

        logger.info(f"[{job_id}] Chunking with strategy: {chunk_strategy}")
        chunks = _chunk(text, chunk_strategy)
        logger.info(f"[{job_id}] Produced {len(chunks)} chunks")

        logger.info(f"[{job_id}] Embedding chunks...")
        embedder = get_embedder()
        vectors = embedder.encode(chunks, show_progress_bar=False).tolist()

        logger.info(f"[{job_id}] Storing in Qdrant...")
        retriever = get_retriever()
        retriever.upsert(
            chunks=chunks,
            vectors=vectors,
            metadata=[
                {
                    "doc_id": doc_id,
                    "filename": file.filename,
                    "chunk_index": i,
                    "chunk_strategy": chunk_strategy,
                    "job_id": job_id,
                }
                for i in range(len(chunks))
            ],
        )

        _jobs[job_id].update({"status": "done", "num_chunks": len(chunks)})
        logger.info(f"[{job_id}] Ingestion complete.")

    except Exception as e:
        logger.exception(f"[{job_id}] Ingestion failed: {e}")
        _jobs[job_id].update({"status": "failed", "error": str(e)})
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if save_path.exists():
            save_path.unlink()

    return IngestStatus(job_id=job_id, **_jobs[job_id])


@router.get("/{job_id}", response_model=IngestStatus)
def get_ingest_status(job_id: str):
    """Check the status of an ingestion job."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    return IngestStatus(job_id=job_id, **_jobs[job_id])
