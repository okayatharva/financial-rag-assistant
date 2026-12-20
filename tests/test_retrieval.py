from unittest.mock import Mock, patch

import pytest

from financial_rag.retrieval import retrieve_chunks


def test_retrieve_chunks():
    collection = Mock()
    collection.count.return_value = 2

    collection.query.return_value = {
        "documents": [["Net profit increased."]],
        "metadatas": [[{
            "source": "profit_report.pdf",
            "page_number": 1,
        }]],
        "distances": [[0.12]],
    }

    with patch(
        "financial_rag.retrieval.generate_embeddings",
        return_value=[[0.1, 0.2, 0.3]],
    ):
        results = retrieve_chunks(
            question="What happened to profit?",
            collection=collection,
            model=None,
            top_k=1,
        )

    assert len(results) == 1
    assert results[0]["text"] == "Net profit increased."
    assert results[0]["metadata"]["source"] == "profit_report.pdf"
    assert results[0]["distance"] == 0.12


def test_empty_question():
    with pytest.raises(ValueError):
        retrieve_chunks(
            question=" ",
            collection=Mock(),
            model=None,
        )


def test_empty_collection():
    collection = Mock()
    collection.count.return_value = 0

    results = retrieve_chunks(
        question="What happened to revenue?",
        collection=collection,
        model=None,
    )

    assert results == []
    collection.query.assert_not_called()


def test_invalid_top_k():
    with pytest.raises(ValueError):
        retrieve_chunks(
            question="What is profit?",
            collection=Mock(),
            model=None,
            top_k=0,
        )