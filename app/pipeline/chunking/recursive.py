"""
Recursive character text splitting: tries to split on natural boundaries
(paragraphs → sentences → words → characters) before falling back to
hard character splits. This is the LangChain default and generally the
best starting point.

Pros: Respects sentence/paragraph boundaries, good balance of quality and speed.
Cons: Chunk sizes can vary; still doesn't understand semantics.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def recursive_chunk(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split text using LangChain's RecursiveCharacterTextSplitter.

    Splits on: ["\n\n", "\n", ". ", " ", ""] in order.

    Args:
        text: Input text to split
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks in characters

    Returns:
        List of text chunks
    """
    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )
    docs = splitter.create_documents([text])
    return [doc.page_content.strip() for doc in docs if doc.page_content.strip()]
