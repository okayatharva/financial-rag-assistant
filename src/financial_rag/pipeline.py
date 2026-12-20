from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from financial_rag.chunking import chunk_page
from financial_rag.embeddings import generate_embeddings
from financial_rag.ingestion import clean_text, extract_pdf_text
from financial_rag.vector_store import store_chunks


@dataclass
class FinancialDocument:
    path: Path
    company: str = "unknown"
    document_type: str = "unknown"
    period: str = "unknown"


def document_id(document: FinancialDocument) -> str:
    """Create a stable identifier for a document."""
    digest = sha256()

    details = [
        document.path.name,
        document.company,
        document.document_type,
        document.period,
    ]

    digest.update(json.dumps(details).encode("utf-8"))

    with document.path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def index_pdfs(
    documents: list[FinancialDocument],
    collection,
    model,
) -> int:
    """Process and store multiple financial PDFs."""

    total_chunks = 0

    for document in documents:
        doc_id = document_id(document)
        pages = extract_pdf_text(document.path)
        chunks = []

        for page in pages:
            page_chunks = chunk_page(
                text=clean_text(page["text"]),
                source=document.path.name,
                page_number=page["page_number"],
                company=document.company,
                document_type=document.document_type,
                period=document.period,
            )

            for chunk in page_chunks:
                chunk["document_id"] = doc_id

            chunks.extend(page_chunks)

        if not chunks:
            continue

        embeddings = generate_embeddings(
            [chunk["text"] for chunk in chunks],
            model,
        )

        store_chunks(collection, chunks, embeddings)
        total_chunks += len(chunks)

    return total_chunks