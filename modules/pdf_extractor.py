"""Extract plain text from an uploaded PDF file."""

import io
from typing import Optional

import pdfplumber


def extract_text(file_bytes: bytes) -> str:
    """
    Extract and concatenate text from every page of a PDF.

    Args:
        file_bytes: Raw bytes of the PDF file.

    Returns:
        A single string with page text separated by double newlines.

    Raises:
        ValueError: If the file cannot be parsed as a PDF.
        RuntimeError: If no text could be extracted (e.g. scanned image PDF).
    """
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages = []
            for page in pdf.pages:
                text: Optional[str] = page.extract_text()
                if text:
                    pages.append(text.strip())
    except Exception as exc:
        raise ValueError(f"Could not parse PDF: {exc}") from exc

    if not pages:
        raise RuntimeError(
            "No text extracted. The PDF may be image-only (scanned). "
            "Please provide a text-based PDF."
        )

    return "\n\n".join(pages)
