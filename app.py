"""
app.py
------
DocuMind: AI-Powered PDF Research Assistant

This file ONLY handles:
- Streamlit UI layout
- file upload
- user interaction (chat input, buttons)
- session state
- displaying results

All actual RAG logic lives in utils/. This keeps app.py easy to read
and easy to explain on a whiteboard: it's just "wiring".
"""
import streamlit as st
import os


def load_dotenv():
    """Load simple KEY=VALUE entries from the local .env file."""
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.isfile(env_path):
        return

    with open(env_path, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(
                key.strip(), value.strip().strip('"').strip("'")
            )

from utils.pdf_loader import load_pdf_pages, get_pdf_page_count
from utils.text_processor import clean_pages, create_chunks
from utils.embeddings import get_embedding_model, EMBEDDING_MODEL_NAME
from utils.vector_store import build_vector_store, DEFAULT_TOP_K
from utils.rag_pipeline import answer_question, summarize_document

load_dotenv()

st.set_page_config(page_title="DocuMind", page_icon="🧠", layout="wide")


# ---------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    """
    Cached so the (fairly large) embedding model is loaded from disk
    only once per app process, not once per question.
    """
    return get_embedding_model()


# ---------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------
def init_session_state():
    defaults = {
        "vector_store": None,
        "chunks": None,
        "doc_name": None,
        "page_count": 0,
        "chat_history": [],   # list of {"question": ..., "answer": ..., "sources": [...]}
        "summary": None,
        "processed_file_id": None,  # used to detect a newly uploaded file
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------
# Document processing (runs once per uploaded file)
# ---------------------------------------------------------------------
def process_uploaded_pdf(uploaded_file):
    """
    Full pipeline: extract -> clean -> chunk -> embed -> index.
    Populates st.session_state with the resulting vector store.
    """
    file_bytes = uploaded_file.getvalue()

    with st.spinner("Extracting text from PDF..."):
        pages = load_pdf_pages(file_bytes)
        total_pages = get_pdf_page_count(file_bytes)

    if not pages:
        st.error(
            "This PDF does not contain extractable text. "
            "It may be a scanned document."
        )
        st.session_state.vector_store = None
        return

    with st.spinner("Cleaning and chunking text..."):
        cleaned_pages = clean_pages(pages)
        chunks = create_chunks(cleaned_pages)

    with st.spinner("Generating embeddings and building search index..."):
        embedding_model = load_embedding_model()
        vector_store = build_vector_store(chunks, embedding_model)

    st.session_state.vector_store = vector_store
    st.session_state.chunks = chunks
    st.session_state.doc_name = uploaded_file.name
    st.session_state.page_count = total_pages
    st.session_state.chat_history = []
    st.session_state.summary = None


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Document")

    if not os.environ.get("GOOGLE_API_KEY"):
        st.error(
            "GOOGLE_API_KEY is not configured. "
            "Copy `.env.example` to `.env` and add your Gemini API key."
        )

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        # Use name+size as a cheap way to detect "this is a new file"
        file_id = f"{uploaded_file.name}-{uploaded_file.size}"
        if file_id != st.session_state.processed_file_id:
            process_uploaded_pdf(uploaded_file)
            st.session_state.processed_file_id = file_id

    st.divider()

    if st.session_state.vector_store is not None:
        st.subheader("Document Info")
        st.text(f"Document: {st.session_state.doc_name}")
        st.text(f"Pages: {st.session_state.page_count}")
        st.text(f"Chunks: {len(st.session_state.chunks)}")
        st.text("Retriever: FAISS")
        st.text(f"Embedding Model: {EMBEDDING_MODEL_NAME.split('/')[-1]}")
        st.text(f"Top K: {DEFAULT_TOP_K}")

        st.divider()
        if st.button("📝 Summarize Document", use_container_width=True):
            if not os.environ.get("GOOGLE_API_KEY"):
                st.error("Please configure GOOGLE_API_KEY first.")
            else:
                with st.spinner("Summarizing document..."):
                    try:
                        st.session_state.summary = summarize_document(st.session_state.chunks)
                    except Exception as e:
                        st.error(f"Something went wrong while summarizing: {e}")

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.info("Upload a PDF to see document info here.")


# ---------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------
st.title("🧠 DocuMind")
st.caption("AI-Powered PDF Research Assistant")

if st.session_state.vector_store is None:
    st.info("Please upload a PDF to start.")
    st.stop()

if st.session_state.summary:
    with st.expander("📝 Document Summary", expanded=True):
        st.write(st.session_state.summary)

# Render existing chat history
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sources"]:
            st.markdown("**Sources**")
            for src in turn["sources"]:
                st.markdown(f"📄 {src}")

# Chat input
question = st.chat_input("Ask a question about your document...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        if not os.environ.get("GOOGLE_API_KEY"):
            st.error(
                "GOOGLE_API_KEY is not configured. "
                "Copy `.env.example` to `.env` and add your Gemini API key."
            )
        else:
            with st.spinner("Thinking..."):
                try:
                    result = answer_question(
                        vector_store=st.session_state.vector_store,
                        question=question,
                        chat_history=st.session_state.chat_history,
                    )
                    st.write(result["answer"])
                    if result["sources"]:
                        st.markdown("**Sources**")
                        for src in result["sources"]:
                            st.markdown(f"📄 {src}")

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": result["answer"],
                        "sources": result["sources"],
                    })
                except EnvironmentError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Something went wrong while generating the answer: {e}")
