from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model(
    model_name: str = DEFAULT_MODEL,
) -> SentenceTransformer:
    """Load the sentence embedding model."""
    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: list[str],
    model: SentenceTransformer,
) -> list[list[float]]:
    """Convert text chunks into embedding vectors."""

    if not texts:
        return []

    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    return vectors.tolist()