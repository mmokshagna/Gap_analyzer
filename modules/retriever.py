"""TF-IDF retriever backed by scikit-learn cosine similarity."""

from typing import List, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RetrieverProtocol(Protocol):
    """Interface every retriever must satisfy."""

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """Return the *top_k* most relevant chunks for *query*."""
        ...


class TFIDFRetriever:
    """
    Fits a TF-IDF matrix over a list of text chunks and returns the
    most similar chunks for a query using cosine similarity.

    Args:
        chunks: Pre-split document chunks to index.
    """

    def __init__(self, chunks: List[str]) -> None:
        if not chunks:
            raise ValueError("Cannot build retriever from an empty chunk list.")
        self._chunks = chunks
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """
        Return up to *top_k* chunks most relevant to *query*.

        Chunks with zero cosine similarity are excluded so the LLM
        is not misled by unrelated content.
        """
        query_vec = self._vectorizer.transform([query])
        scores: np.ndarray = cosine_similarity(query_vec, self._matrix).flatten()

        # Keep only chunks with a positive similarity score
        positive_mask = scores > 0
        if not positive_mask.any():
            return []

        ranked = np.argsort(scores)[::-1]
        selected = [i for i in ranked if positive_mask[i]][:top_k]
        return [self._chunks[i] for i in selected]
