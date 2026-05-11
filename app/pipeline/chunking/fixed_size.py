"""
Fixed-size chunking: splits text into chunks of exactly `chunk_size` characters
with `overlap` characters of overlap between consecutive chunks.

Pros: Simple, predictable chunk sizes, fast.
Cons: Splits mid-sentence, ignores semantic boundaries.
"""


def fixed_size_chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split text into fixed-size character chunks with overlap.

    Args:
        text: Input text to split
        chunk_size: Target size of each chunk in characters
        overlap: Number of characters to overlap between chunks

    Returns:
        List of text chunks
    """
    if not text.strip():
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
