from pathlib import Path

import chromadb


def get_collection(
    db_path: str | Path = "chroma_db",
    collection_name: str = "financial_documents",
):
    """Open or create the local document collection."""

    client = chromadb.PersistentClient(path=str(db_path))

    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )


def store_chunks(collection, chunks: list[dict], embeddings: list[list[float]]):
    """Store chunk text, metadata and embeddings."""

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have the same length")

    if not chunks:
        return

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        doc_id = chunk.get("document_id", chunk["source"])

        chunk_id = (
            f"{doc_id}:"
            f"{chunk['page_number']}:"
            f"{chunk['chunk_index']}"
        )

        ids.append(chunk_id)
        documents.append(chunk["text"])

        metadata = {
            "source": chunk["source"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
            "company": chunk.get("company", "unknown"),
            "document_type": chunk.get("document_type", "unknown"),
            "period": chunk.get("period", "unknown"),
            "document_id": doc_id,
        }

        metadatas.append(metadata)

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )