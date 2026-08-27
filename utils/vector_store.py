"""
vector_store.py
----------------
Responsible for ONE thing: building a FAISS vector store from document
chunks, and retrieving the most relevant chunks for a given question.

We use FAISS (Facebook AI Similarity Search) because it's a simple,
fast, in-memory vector index that needs no external server or database
to run — perfect for a single-PDF, single-session app like this one.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

DEFAULT_TOP_K = 4


def build_vector_store(chunks: list[dict], embedding_model) -> FAISS:
    """
    Build a FAISS index from a list of chunk dicts (as produced by
    text_processor.create_chunks).

    Each chunk becomes a LangChain `Document`:
        - page_content -> the chunk's text (this is what gets embedded)
        - metadata      -> chunk_id, start_page, end_page, word_count, char_count
                           (this rides along so we can cite sources later,
                           WITHOUT affecting the embedding itself)
    """
    documents = [
        Document(
            page_content=chunk["text"],
            metadata={
                "chunk_id": chunk["chunk_id"],
                "start_page": chunk["start_page"],
                "end_page": chunk["end_page"],
                "word_count": chunk["word_count"],
                "char_count": chunk["char_count"],
            },
        )
        for chunk in chunks
    ]

    vector_store = FAISS.from_documents(documents, embedding_model)
    return vector_store


def retrieve_relevant_chunks(vector_store: FAISS, query: str, k: int = DEFAULT_TOP_K) -> list[Document]:
    """
    Embed the query and return the top-k most similar chunks (as
    LangChain Documents, each carrying its page-number metadata).
    """
    if vector_store is None:
        return []
    return vector_store.similarity_search(query, k=k)
