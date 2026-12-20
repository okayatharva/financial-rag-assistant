from financial_rag.vector_store import get_collection, store_chunks


def test_store_and_retrieve(tmp_path):
    collection = get_collection(
        db_path=tmp_path / "test_chroma_db",
        collection_name="test_financial_docs",
    )

    chunks = [
        {
            "text": "Net profit increased by 10%.",
            "source": "profit_report.pdf",
            "company": "Example Bank",
            "document_type": "profit_report",
            "period": "Q2 2025",
            "page_number": 1,
            "chunk_index": 0,
        },
        {
            "text": "Revenue increased by 8%.",
            "source": "revenue_report.pdf",
            "company": "Example Bank",
            "document_type": "revenue_report",
            "period": "Q2 2025",
            "page_number": 2,
            "chunk_index": 0,
        },
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    store_chunks(collection, chunks, embeddings)

    assert collection.count() == 2

    results = collection.query(
        query_embeddings=[[0.0, 1.0, 0.0]],
        n_results=1,
    )

    assert results["metadatas"][0][0]["source"] == "revenue_report.pdf"