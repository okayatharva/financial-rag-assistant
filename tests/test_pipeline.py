import pymupdf

from financial_rag.pipeline import FinancialDocument, index_pdfs
from financial_rag.vector_store import get_collection


def test_index_multiple_pdfs(tmp_path, monkeypatch):
    profit_path = tmp_path / "profit_report.pdf"
    revenue_path = tmp_path / "revenue_report.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Net profit increased by 10%.")
        pdf.save(profit_path)

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Revenue increased by 8%.")
        pdf.save(revenue_path)

    def fake_embeddings(texts, model):
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        "financial_rag.pipeline.generate_embeddings",
        fake_embeddings,
    )

    collection = get_collection(
        db_path=tmp_path / "test_pipeline_db",
        collection_name="test_pipeline",
    )

    documents = [
        FinancialDocument(
            path=profit_path,
            company="Example Bank",
            document_type="profit_report",
            period="Q2 2025",
        ),
        FinancialDocument(
            path=revenue_path,
            company="Example Bank",
            document_type="revenue_report",
            period="Q2 2025",
        ),
    ]

    count = index_pdfs(
        documents=documents,
        collection=collection,
        model=None,
    )

    assert count == 2
    assert collection.count() == 2

    results = collection.get(include=["metadatas"])

    sources = {
        metadata["source"]
        for metadata in results["metadatas"]
    }

    assert sources == {
        "profit_report.pdf",
        "revenue_report.pdf",
    }