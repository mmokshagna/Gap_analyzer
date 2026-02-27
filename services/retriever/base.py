"""
services/retriever/base.py

Shared contract for all retriever implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from services.chunking import Chunk


# ── Result type ───────────────────────────────────────────────────────────────


@dataclass
class RetrievedChunk:
    """A chunk returned by a retriever, augmented with its relevance score."""

    chunk_id: str
    text: str
    score: float            # similarity / relevance score; higher = more relevant
    page_start: Optional[int]
    page_end: Optional[int]

    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float) -> "RetrievedChunk":
        """Convenience constructor: promote a :class:`~services.chunking.Chunk`."""
        return cls(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            score=score,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
        )


# ── Abstract base class ───────────────────────────────────────────────────────


class Retriever(ABC):
    """
    Interface that every retriever implementation must satisfy.

    Lifecycle
    ---------
    1. Instantiate the concrete subclass.
    2. Call :meth:`build_index` once with the full corpus of chunks.
    3. Call :meth:`retrieve` as many times as needed.

    Subclasses must be stateful (store the index internally) so that
    :meth:`retrieve` can be called repeatedly without re-indexing.
    """

    @abstractmethod
    def build_index(self, chunks: List[Chunk]) -> None:
        """
        Index *chunks* so that :meth:`retrieve` can serve queries.

        Parameters
        ----------
        chunks:
            Non-empty list of :class:`~services.chunking.Chunk` objects
            produced by ``services.chunking.chunk_pages``.

        Raises
        ------
        ValueError
            If *chunks* is empty or the index cannot be built.
        """
        ...

    @abstractmethod
    def retrieve(self, query: str, k: int = 3) -> List[RetrievedChunk]:
        """
        Return the *k* most relevant chunks for *query*, ranked by score.

        Results are returned in descending score order.  Implementations
        should return fewer than *k* results rather than padding with
        zero-score chunks when the corpus is small or no match exists.

        Parameters
        ----------
        query:
            Free-text query string (e.g. a control description + keywords).
        k:
            Maximum number of results to return.  Must be >= 1.

        Returns
        -------
        List[RetrievedChunk]
            Ranked list; may be empty if nothing scores above zero.

        Raises
        ------
        RuntimeError
            If called before :meth:`build_index`.
        ValueError
            If *k* < 1.
        """
        ...
