"""
services/pdf_parser.py

Extract and clean text from a PDF supplied as either a Streamlit
UploadedFile / BytesIO object or a filesystem path.
"""

import io
import re
from pathlib import Path
from typing import BinaryIO, List, TypedDict, Union


import pdfplumber


# ── Return types ─────────────────────────────────────────────────────────────


class PageResult(TypedDict):
    page: int   # 1-based page number
    text: str   # cleaned text for this page; empty string if no text found


class ParseResult(TypedDict):
    full_text: str          # all pages joined with double newline
    pages: List[PageResult] # per-page breakdown


# ── Text cleaning ─────────────────────────────────────────────────────────────

# Collapse 3+ consecutive newlines into exactly two (one blank line = paragraph break)
_MULTI_BLANK_LINE = re.compile(r"\n{3,}")

# Collapse runs of spaces/tabs on a single line into one space
_INLINE_WHITESPACE = re.compile(r"[^\S\n]+")

# Remove trailing whitespace at the end of every line
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)


def _clean(raw: str) -> str:
    """
    Normalise whitespace in *raw* while preserving intentional paragraph breaks.

    Steps:
      1. Normalise line-internal whitespace (tabs, multiple spaces → single space).
      2. Strip trailing spaces from every line.
      3. Collapse 3+ consecutive blank lines to a single blank line.
      4. Strip leading/trailing whitespace from the whole block.
    """
    text = _INLINE_WHITESPACE.sub(" ", raw)
    text = _TRAILING_SPACE.sub("", text)
    text = _MULTI_BLANK_LINE.sub("\n\n", text)
    return text.strip()


# ── Source normalisation ──────────────────────────────────────────────────────


def _to_bytes_io(source: Union[str, Path, BinaryIO]) -> io.BytesIO:
    """
    Convert *source* to a :class:`io.BytesIO` that pdfplumber can open.

    Accepts:
    - A file-system path (``str`` or ``pathlib.Path``)
    - Any binary file-like object, including Streamlit's ``UploadedFile``
    """
    if isinstance(source, (str, Path)):
        return io.BytesIO(Path(source).read_bytes())

    # File-like: read current position to end, then rewind so the caller
    # can still use the object afterwards.
    data = source.read()
    source.seek(0)
    return io.BytesIO(data)


# ── Public API ────────────────────────────────────────────────────────────────


def parse_pdf(source: Union[str, Path, BinaryIO]) -> ParseResult:
    """
    Extract and clean text from a PDF.

    Parameters
    ----------
    source:
        A file-system path (``str`` / ``pathlib.Path``) **or** any binary
        file-like object, e.g. a Streamlit ``UploadedFile`` or ``io.BytesIO``.

    Returns
    -------
    ParseResult
        ``full_text`` — all page text joined by ``"\\n\\n"``.
        ``pages``     — list of ``{"page": int, "text": str}`` dicts (1-based).
                        Pages with no extractable text have ``text == ""``.

    Raises
    ------
    ValueError
        If *source* cannot be opened as a PDF.
    """
    try:
        buf = _to_bytes_io(source)
    except (OSError, IOError) as exc:
        raise ValueError(f"Cannot read source: {exc}") from exc

    try:
        pdf = pdfplumber.open(buf)
    except Exception as exc:
        raise ValueError(f"Cannot parse PDF: {exc}") from exc

    pages: List[PageResult] = []

    with pdf:
        for i, page in enumerate(pdf.pages, start=1):
            raw: str = page.extract_text() or ""
            pages.append(PageResult(page=i, text=_clean(raw)))

    # Build full_text from non-empty pages only so we don't pad with blank entries
    full_text = "\n\n".join(p["text"] for p in pages if p["text"])

    return ParseResult(full_text=full_text, pages=pages)
