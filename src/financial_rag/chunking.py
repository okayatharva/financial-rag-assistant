def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    """Split text into overlapping character chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    if not text.strip():
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return chunks


def chunk_page(
    text: str,
    source: str,
    page_number: int,
    chunk_size: int = 1000,
    overlap: int = 150,
    *,
    company: str = "unknown",
    document_type: str = "unknown",
    period: str = "unknown",
) -> list[dict]:
    """Split a page into chunks and attach document metadata."""

    text_chunks = chunk_text(text, chunk_size, overlap)

    return [
        {
            "text": chunk,
            "source": source,
            "page_number": page_number,
            "chunk_index": index,
            "company": company,
            "document_type": document_type,
            "period": period,
        }
        for index, chunk in enumerate(text_chunks)
    ]