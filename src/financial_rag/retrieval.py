from financial_rag.embeddings import generate_embeddings


def retrieve_chunks(
    question: str,
    collection,
    model,
    top_k: int = 3,
) -> list[dict]:
    """Retrieve document chunks similar to a question."""

    if not question.strip():
        raise ValueError("Question must not be empty")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    count = collection.count()

    if count == 0:
        return []

    query_vector = generate_embeddings([question], model)[0]

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    matches = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        matches.append({
            "text": text,
            "metadata": metadata,
            "distance": distance,
        })

    return matches