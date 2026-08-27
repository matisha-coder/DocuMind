"""
rag_pipeline.py
----------------
This is the heart of the application: it ties together retrieval
(FAISS) and generation (Gemini) into the actual RAG pipeline.

Responsibilities:
- Retrieve relevant chunks for a question
- Build a prompt (context + chat history + question)
- Call Gemini to generate an answer
- Format source page citations from chunk metadata
- Provide a simple document summarization helper

Nothing about Streamlit lives here — this file could be reused by a
CLI script or a different frontend without any changes.
"""

import os
from importlib import import_module
from typing import Any

from utils.vector_store import retrieve_relevant_chunks, DEFAULT_TOP_K
from utils.prompts import RAG_PROMPT, SUMMARY_PROMPT, COMBINE_SUMMARIES_PROMPT

GEMINI_MODEL_NAME = "gemini-3.6-flash"


def get_llm() -> Any:
    """
    Create the Gemini chat model instance.

    Reads GOOGLE_API_KEY from the environment (loaded via python-dotenv
    in app.py). Raises a clear error if it's missing, rather than
    letting a confusing API error surface later.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set. Please add it to your .env file. "
            "See .env.example for the expected format."
        )

    try:
        # Lazy import keeps the rest of the pipeline importable when the
        # optional Gemini integration is not installed.
        google_genai = import_module("langchain_google_genai")
        chat_model = google_genai.ChatGoogleGenerativeAI
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "Gemini support requires 'langchain-google-genai'. "
            "Install it with: pip install -U langchain-google-genai"
        ) from exc

    return chat_model(
        model=GEMINI_MODEL_NAME,
        google_api_key=api_key,
        temperature=0.2,  # low temperature -> more factual, less creative
    )


def _format_chat_history(chat_history: list[dict]) -> str:
    """
    Turn the last few Q&A turns into a short text block so Gemini can
    resolve references like "it" / "its" in follow-up questions.

    We only include the last 3 turns to keep the prompt small and
    avoid the model getting distracted by old context.
    """
    if not chat_history:
        return "(no previous conversation)"

    recent = chat_history[-3:]
    lines = []
    for turn in recent:
        lines.append(f"User: {turn['question']}")
        lines.append(f"Assistant: {turn['answer']}")
    return "\n".join(lines)


def _response_to_text(response: Any) -> str:
    """Extract plain text from string or structured model response content."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                block_text = block.get("text")
                if isinstance(block_text, str):
                    text_parts.append(block_text)
            else:
                block_text = getattr(block, "text", None)
                if isinstance(block_text, str):
                    text_parts.append(block_text)
        return "".join(text_parts).strip()

    raise TypeError(f"Unsupported model response content type: {type(content).__name__}")


def _format_sources(retrieved_docs) -> list[str]:
    """
    Turn retrieved chunk metadata into a clean, deduplicated list of
    source citations like "Page 3" or "Pages 7-8".

    Page numbers are read directly from chunk metadata that was
    validated at chunk-creation time (see text_processor._validate_chunk),
    so we never fabricate a page number here.
    """
    page_ranges = set()
    for doc in retrieved_docs:
        start = doc.metadata.get("start_page")
        end = doc.metadata.get("end_page")
        if start is None or end is None:
            continue  # defensive: skip anything without valid page info
        page_ranges.add((start, end))

    formatted = []
    for start, end in sorted(page_ranges):
        if start == end:
            formatted.append(f"Page {start}")
        else:
            formatted.append(f"Pages {start}-{end}")
    return formatted


def answer_question(vector_store, question: str, chat_history: list[dict], k: int = DEFAULT_TOP_K) -> dict:
    """
    Run the full RAG pipeline for a single question.

    Returns:
        {
            "answer": str,
            "sources": list[str],   # e.g. ["Page 2", "Pages 3-4"]
        }
    """
    retrieved_docs = retrieve_relevant_chunks(vector_store, question, k=k)

    if not retrieved_docs:
        return {
            "answer": "The answer was not found in the uploaded document.",
            "sources": [],
        }

    context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)
    chat_history_text = _format_chat_history(chat_history)

    prompt_text = RAG_PROMPT.format(
        context=context,
        chat_history=chat_history_text,
        question=question,
    )

    llm = get_llm()
    response = llm.invoke(prompt_text)

    return {
        "answer": _response_to_text(response),
        "sources": _format_sources(retrieved_docs),
    }


def summarize_document(chunks: list[dict], group_size: int = 6) -> str:
    """
    Simple two-stage ("map then combine") summarization:

    1. Group chunks into small batches and summarize each batch.
    2. Combine the batch summaries into one final summary.

    This is intentionally simple — no map-reduce framework, no
    recursive summarization tree. For a single research-paper-sized
    PDF, two stages is enough and stays easy to explain.
    """
    if not chunks:
        return "The document has no extractable text to summarize."

    llm = get_llm()

    batch_summaries = []
    for i in range(0, len(chunks), group_size):
        batch = chunks[i:i + group_size]
        batch_text = "\n\n".join(c["text"] for c in batch)
        prompt_text = SUMMARY_PROMPT.format(text=batch_text)
        response = llm.invoke(prompt_text)
        batch_summaries.append(_response_to_text(response))

    # If the whole document fit in one batch, that single summary IS
    # the final summary — no need for a combine step.
    if len(batch_summaries) == 1:
        return batch_summaries[0]

    combined_prompt = COMBINE_SUMMARIES_PROMPT.format(
        summaries="\n\n".join(batch_summaries)
    )
    final_response = llm.invoke(combined_prompt)
    return _response_to_text(final_response)
