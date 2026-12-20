import pymupdf

from financial_rag.ingestion import clean_text, extract_pdf_text


def test_extract_pdf_text(tmp_path):
    pdf_path = tmp_path / "sample_report.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Credit risk increased.")
        document.save(pdf_path)

    pages = extract_pdf_text(pdf_path)

    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert "Credit risk increased." in pages[0]["text"]


def test_clean_text():
    text = "Credit    risk\nincreased   in 2025."

    assert clean_text(text) == "Credit risk increased in 2025."