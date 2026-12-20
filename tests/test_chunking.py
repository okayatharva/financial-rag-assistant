import pytest

from financial_rag.chunking import chunk_page, chunk_text


def test_chunk_text():
    assert chunk_text("ABCDEFGHIJ", chunk_size=4, overlap=1) == [
        "ABCD",
        "DEFG",
        "GHIJ",
    ]


def test_empty_text():
    assert chunk_text("") == []


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Example", chunk_size=4, overlap=4)


def test_chunk_page_metadata():
    chunks = chunk_page(
        text="Credit risk increased.",
        source="annual_report.pdf",
        page_number=42,
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Credit risk increased."
    assert chunks[0]["source"] == "annual_report.pdf"
    assert chunks[0]["page_number"] == 42
    assert chunks[0]["chunk_index"] == 0


def test_financial_document_metadata():
    chunks = chunk_page(
        text="Revenue increased by 8%.",
        source="ING_revenue.pdf",
        page_number=3,
        company="ING",
        document_type="revenue_report",
        period="Q2 2025",
    )

    assert chunks[0]["company"] == "ING"
    assert chunks[0]["document_type"] == "revenue_report"
    assert chunks[0]["period"] == "Q2 2025"
    assert chunks[0]["source"] == "ING_revenue.pdf"