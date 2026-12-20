from pathlib import Path

import pymupdf


def extract_pdf_text(pdf_path: str | Path) -> list[dict]:
    """Extract text from each page of a PDF."""

    pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            pages.append({
                "page_number": page_number,
                "text": page.get_text(),
            })

    return pages


def clean_text(text: str) -> str:
    """Normalize whitespace in extracted text."""

    return " ".join(text.split())