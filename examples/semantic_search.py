from tempfile import TemporaryDirectory

from financial_rag.chunking import chunk_page
from financial_rag.embeddings import (
    generate_embeddings,
    load_embedding_model,
)
from financial_rag.retrieval import retrieve_chunks
from financial_rag.vector_store import get_collection, store_chunks


def main():
    chunks = []

    chunks.extend(
        chunk_page(
            text="Net profit increased by 10% in Q2 2025.",
            source="profit_report.pdf",
            page_number=1,
            company="Example Bank",
            document_type="profit_report",
            period="Q2 2025",
        )
    )

    chunks.extend(
        chunk_page(
            text="Revenue increased by 8% in Q2 2025.",
            source="revenue_report.pdf",
            page_number=2,
            company="Example Bank",
            document_type="revenue_report",
            period="Q2 2025",
        )
    )

    model = load_embedding_model()
    embeddings = generate_embeddings(
        [chunk["text"] for chunk in chunks],
        model,
    )

    with TemporaryDirectory() as db_path:
        collection = get_collection(db_path=db_path)
        store_chunks(collection, chunks, embeddings)

        question = "How much did revenue grow?"
        results = retrieve_chunks(
            question,
            collection,
            model,
            top_k=2,
        )

        print(f"\nQuestion: {question}")

        for result in results:
            print(f"\nText: {result['text']}")
            print(f"Source: {result['metadata']['source']}")
            print(f"Page: {result['metadata']['page_number']}")
            print(f"Distance: {result['distance']:.4f}")


if __name__ == "__main__":
    main()