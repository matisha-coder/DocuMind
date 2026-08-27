"""
embeddings.py
-------------
Responsible for ONE thing: loading the Hugging Face embedding model
that turns text into vectors.

We use sentence-transformers/all-MiniLM-L6-v2 because it's:
- small and fast (runs fine on CPU, no GPU needed)
- a well-known, well-tested general-purpose sentence embedding model
- produces 384-dimensional vectors, which keeps FAISS fast and light

The loading itself is cached at the Streamlit layer (see app.py's
@st.cache_resource) so the model is only downloaded/loaded once per
session, not on every question.
"""

from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Return a LangChain-compatible embedding model instance.

    This same object is used both to embed document chunks when building
    the FAISS index, and to embed the user's question at query time —
    it's important both sides use the SAME model, otherwise the vectors
    wouldn't be comparable.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
