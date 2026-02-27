"""Split a long text into overlapping word-based chunks."""

from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 80,
) -> List[str]:
    """
    Split *text* into overlapping chunks of *chunk_size* words.

    Args:
        text:       The full document text.
        chunk_size: Maximum words per chunk.
        overlap:    Number of words shared between consecutive chunks.

    Returns:
        A list of non-empty string chunks.

    Raises:
        ValueError: If chunk_size <= overlap.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap.")

    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step

    return chunks
