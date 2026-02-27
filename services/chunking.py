"""
services/chunking.py

Split page-level text into overlapping Chunks that respect paragraph
boundaries where possible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, TypedDict


# ── Public types ──────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    chunk_id: str           # deterministic sequential id, e.g. "chunk-0003"
    text: str               # cleaned chunk text ready for embedding / retrieval
    page_start: Optional[int]  # first PDF page contributing to this chunk (1-based)
    page_end: Optional[int]    # last  PDF page contributing to this chunk (1-based)


# TypedDict that matches the output of services/pdf_parser.py → pages list
class _PageEntry(TypedDict):
    page: int
    text: str


# ── Internal helpers ──────────────────────────────────────────────────────────


@dataclass
class _Para:
    """A single paragraph annotated with its source page number."""

    page: int
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


# Matches two or more consecutive newlines (paragraph separator)
_PARA_SEP = re.compile(r"\n{2,}")


def _to_paragraphs(pages: List[_PageEntry], max_para_words: int) -> List[_Para]:
    """
    Convert page entries into a flat list of annotated paragraphs.

    Pages with no text are skipped. Paragraphs that exceed *max_para_words*
    (i.e. text walls with no blank-line breaks) are hard-split on word
    boundaries so that the chunker never receives a unit larger than one chunk.
    """
    result: List[_Para] = []

    for entry in pages:
        page_num: int = entry["page"]
        raw_paras = _PARA_SEP.split(entry["text"])

        for raw in raw_paras:
            text = raw.strip()
            if not text:
                continue

            words = text.split()

            if len(words) <= max_para_words:
                result.append(_Para(page=page_num, text=text))
            else:
                # Paragraph is too long to fit in one chunk — split by words.
                # No sub-overlap here; the chunker applies overlap at the
                # paragraph level above.
                for start in range(0, len(words), max_para_words):
                    segment = " ".join(words[start : start + max_para_words])
                    result.append(_Para(page=page_num, text=segment))

    return result


def _tail_overlap(paras: List[_Para], overlap_words: int) -> List[_Para]:
    """
    Return the shortest suffix of *paras* whose total word count meets
    or exceeds *overlap_words*.  Falls back to the entire list if the
    total is smaller than the target.

    Collecting from the tail preserves paragraph order in the overlap
    and avoids splitting mid-paragraph.
    """
    carried: List[_Para] = []
    total = 0

    for para in reversed(paras):
        carried.insert(0, para)
        total += para.word_count
        if total >= overlap_words:
            break

    return carried


def _build_chunk(paras: List[_Para], idx: int) -> Chunk:
    """Assemble a :class:`Chunk` from a list of paragraphs."""
    text = "\n\n".join(p.text for p in paras)
    page_nums = [p.page for p in paras if p.page is not None]

    return Chunk(
        chunk_id=f"chunk-{idx:04d}",
        text=text,
        page_start=min(page_nums) if page_nums else None,
        page_end=max(page_nums) if page_nums else None,
    )


# ── Public API ────────────────────────────────────────────────────────────────


def chunk_pages(
    pages: List[_PageEntry],
    chunk_words: int = 550,
    overlap_words: int = 100,
) -> List[Chunk]:
    """
    Split a list of page entries into overlapping :class:`Chunk` objects.

    Strategy
    --------
    1. Split each page's text on blank lines (``\\n\\n``) to get paragraphs.
       Single paragraphs longer than *chunk_words* are hard-split by words.
    2. Greedily accumulate paragraphs into a chunk until adding the next
       paragraph would exceed *chunk_words*.
    3. On overflow: emit the current chunk, then seed the next chunk with
       the shortest paragraph-aligned suffix of the emitted chunk that
       reaches *overlap_words* words.  This keeps context continuous across
       chunk boundaries without splitting mid-paragraph.
    4. ``page_start`` / ``page_end`` reflect the PDF pages spanned by the
       paragraphs actually included in the chunk (overlap paragraphs may
       expand the range slightly — this is intentional and accurate).

    Parameters
    ----------
    pages:
        List of ``{"page": int, "text": str}`` dicts as returned by
        ``services.pdf_parser.parse_pdf``.  Pages with empty text are skipped.
    chunk_words:
        Target maximum word count per chunk.  The actual count may exceed
        this by one paragraph's worth of words when a paragraph cannot be
        split further.
    overlap_words:
        Minimum word count carried over from the previous chunk.  Must be
        strictly less than *chunk_words*.

    Returns
    -------
    List[Chunk]
        Ordered list of chunks; empty list if all pages have no text.

    Raises
    ------
    ValueError
        If ``overlap_words >= chunk_words``.
    """
    if overlap_words >= chunk_words:
        raise ValueError(
            f"overlap_words ({overlap_words}) must be less than "
            f"chunk_words ({chunk_words})."
        )

    all_paras = _to_paragraphs(pages, max_para_words=chunk_words)
    if not all_paras:
        return []

    chunks: List[Chunk] = []
    window: List[_Para] = []   # paragraphs in the current chunk
    window_words: int = 0

    for para in all_paras:
        wc = para.word_count

        # Flush the window when the next paragraph would overflow.
        if window and window_words + wc > chunk_words:
            chunks.append(_build_chunk(window, len(chunks)))

            # Seed next chunk with paragraph-aligned overlap from the tail.
            window = _tail_overlap(window, overlap_words)
            window_words = sum(p.word_count for p in window)

        window.append(para)
        window_words += wc

    # Emit the final (possibly undersized) chunk.
    if window:
        chunks.append(_build_chunk(window, len(chunks)))

    return chunks
