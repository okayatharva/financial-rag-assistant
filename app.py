from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from financial_rag.embeddings import load_embedding_model
from financial_rag.generation import generate_answer
from financial_rag.pipeline import FinancialDocument, index_pdfs
from financial_rag.retrieval import retrieve_chunks
from financial_rag.vector_store import get_collection


st.set_page_config(
    page_title="Financial RAG Assistant",
    layout="wide",
)

st.title("Financial RAG Assistant")
st.write(
    "Upload financial reports and ask questions "
    "to receive simple explanations with sources."
)


@st.cache_resource
def get_model():
    return load_embedding_model()


uploads = st.file_uploader(
    "Upload financial PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

documents = []

for index, upload in enumerate(uploads):
    st.subheader(upload.name)

    company = st.text_input(
        "Company",
        key=f"company_{index}",
    )

    document_type = st.selectbox(
        "Document type",
        [
            "annual_report",
            "quarterly_report",
            "profit_report",
            "revenue_report",
            "balance_sheet",
            "credit_policy",
            "risk_report",
            "other",
        ],
        key=f"type_{index}",
    )

    period = st.text_input(
        "Reporting period",
        placeholder="Q2 2025",
        key=f"period_{index}",
    )

    documents.append({
        "upload": upload,
        "company": company or "unknown",
        "document_type": document_type,
        "period": period or "unknown",
    })


if st.button("Process PDFs", disabled=not documents):
    try:
        with TemporaryDirectory() as upload_dir:
            pdf_documents = []

            for index, document in enumerate(documents):
                upload = document["upload"]

                folder = Path(upload_dir) / str(index)
                folder.mkdir()

                filename = Path(upload.name).name
                pdf_path = folder / filename
                pdf_path.write_bytes(upload.getvalue())

                pdf_documents.append(
                    FinancialDocument(
                        path=pdf_path,
                        company=document["company"],
                        document_type=document["document_type"],
                        period=document["period"],
                    )
                )

            with st.spinner("Processing PDFs..."):
                model = get_model()
                db_directory = TemporaryDirectory()

                collection = get_collection(
                    db_path=db_directory.name,
                )

                count = index_pdfs(
                    documents=pdf_documents,
                    collection=collection,
                    model=model,
                )

            if count:
                st.session_state["db_directory"] = db_directory
                st.session_state["collection"] = collection

                st.success(
                    f"Successfully processed {count} chunks."
                )
            else:
                st.warning(
                    "No readable text found in the PDFs."
                )

    except Exception as error:
        st.error(f"Could not process PDFs: {error}")


if "collection" in st.session_state:
    st.divider()
    st.subheader("Ask a financial question")

    question = st.text_input(
        "Your question",
        placeholder="How did Swedbank's other income change?",
    )

    if st.button("Generate Answer") and question.strip():
        try:
            with st.spinner("Searching financial documents..."):
                results = retrieve_chunks(
                    question=question,
                    collection=st.session_state["collection"],
                    model=get_model(),
                    top_k=3,
                )

            if not results:
                st.warning("No matching passages found.")
            else:
                with st.spinner("Generating a simple answer..."):
                    answer = generate_answer(
                        question=question,
                        results=results,
                    )

                st.subheader("Answer")
                st.write(answer)

                with st.expander(
                    "Sources and supporting passages"
                ):
                    for index, result in enumerate(
                        results, start=1
                    ):
                        metadata = result["metadata"]

                        st.write(
                            f"[{index}] {metadata['source']} | "
                            f"Page {metadata['page_number']} | "
                            f"{metadata['period']}"
                        )

                        st.write(result["text"])
                        st.divider()

        except Exception as error:
            st.error(
                f"Could not generate an answer: {error}"
            )