"""
Semantic chunking: groups sentences into chunks based on embedding similarity.
Sentences that are semantically similar are kept together; chunks are split
when the topic shifts (measured by cosine distance between adjacent sentence embeddings).

Pros: Produces topically coherent chunks — best for faithfulness.
Cons: Slower (requires embedding every sentence), variable chunk sizes.

Implementation: Uses the LangChain SemanticChunker with the
sentence-transformers embedder adapter.
"""

from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker


def semantic_chunk(text: str, breakpoint_threshold: float = 0.75) -> list[str]:
    """
    Split text into semantically coherent chunks.

    Uses cosine similarity between adjacent sentence embeddings to detect
    topic boundaries. A new chunk starts when similarity drops below
    `breakpoint_threshold`.

    Args:
        text: Input text to split
        breakpoint_threshold: Percentile threshold for determining split points
            (higher = fewer, larger chunks)

    Returns:
        List of semantically coherent text chunks
    """
    if not text.strip():
        return []

    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        chunker = SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=breakpoint_threshold,
        )

        docs = chunker.create_documents([text])
        return [doc.page_content.strip() for doc in docs if doc.page_content.strip()]

    except ImportError:
        # langchain_experimental not installed — fall back to recursive
        import warnings
        warnings.warn(
            "langchain_experimental not installed. Falling back to recursive chunking. "
            "Install with: pip install langchain-experimental"
        )
        from app.pipeline.chunking.recursive import recursive_chunk
        return recursive_chunk(text)
