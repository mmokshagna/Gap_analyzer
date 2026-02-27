"""
services/retriever/tfidf_retriever.py

TF-IDF retriever backed by scikit-learn cosine similarity.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.exceptions import NotFittedError

from services.chunking import Chunk
from services.retriever.base import RetrievedChunk, Retriever


class TFIDFRetriever(Retriever):
    """
    Retriever that builds a TF-IDF matrix over a chunk corpus and ranks
    results by cosine similarity.

    Parameters
    ----------
    min_df:
        Minimum document frequency passed to :class:`TfidfVectorizer`.
        The default of 1 keeps rare but potentially important policy terms.
    ngram_range:
        N-gram range for the vectorizer.  Bigrams (1, 2) capture two-word
        phrases like "access control" or "patch management" that frequently
        appear in SOC 2 policy text.
    """

    def __init__(
        self,
        min_df: int = 1,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        self._vectorizer: TfidfVectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,   # replace raw tf with 1 + log(tf) — reduces
        )                        # dominance of very frequent terms
        self._matrix: Optional[np.ndarray] = None
        self._chunks: List[Chunk] = []
        self._indexed: bool = False

    # ── Retriever interface ───────────────────────────────────────────────────

    def build_index(self, chunks: List[Chunk]) -> None:
        """
        Fit the TF-IDF vectorizer and store the document matrix.

        Parameters
        ----------
        chunks:
            Non-empty list of :class:`~services.chunking.Chunk` objects.

        Raises
        ------
        ValueError
            If *chunks* is empty.
        """
        if not chunks:
            raise ValueError("Cannot build index from an empty chunk list.")

        self._chunks = list(chunks)
        corpus = [c.text for c in self._chunks]
        self._matrix = self._vectorizer.fit_transform(corpus)
        self._indexed = True

    def retrieve(self, query: str, k: int = 3) -> List[RetrievedChunk]:
        """
        Return the top-*k* chunks most similar to *query*.

        Chunks with a cosine similarity of exactly 0.0 are excluded — they
        share no vocabulary with the query and would add noise to the LLM
        context window.

        Parameters
        ----------
        query:
            Free-text query string.  An empty or whitespace-only query
            returns an empty list rather than raising an error.
        k:
            Maximum results to return.  Must be >= 1.

        Returns
        -------
        List[RetrievedChunk]
            Descending score order; may be shorter than *k* when few chunks
            have non-zero similarity, or empty if the query is blank.

        Raises
        ------
        RuntimeError
            If called before :meth:`build_index`.
        ValueError
            If *k* < 1.
        """
        if not self._indexed:
            raise RuntimeError(
                "Index has not been built. Call build_index() before retrieve()."
            )
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")

        # Blank query → nothing meaningful to rank.
        if not query or not query.strip():
            return []

        query_vec = self._vectorizer.transform([query])
        scores: np.ndarray = cosine_similarity(query_vec, self._matrix).flatten()

        # Filter zero-similarity entries before ranking.
        positive_indices = np.where(scores > 0.0)[0]
        if positive_indices.size == 0:
            return []

        # Sort the positive-only subset descending by score.
        ranked = positive_indices[np.argsort(scores[positive_indices])[::-1]]
        top_indices = ranked[:k]

        return [
            RetrievedChunk.from_chunk(self._chunks[i], float(scores[i]))
            for i in top_indices
        ]
