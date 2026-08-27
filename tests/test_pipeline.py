"""
test_pipeline.py
-----------------
Basic tests for the non-LLM parts of the pipeline: PDF extraction,
cleaning, chunking, and metadata correctness. These do NOT call the
Gemini API, so they run fast and don't need an API key.

Run with:
    pytest tests/
"""

import sys
import os
import fitz  # PyMuPDF, used here only to build a tiny test PDF in-memory

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.pdf_loader import load_pdf_pages, get_pdf_page_count
from utils.text_processor import clean_text, clean_pages, create_chunks, _validate_chunk


def make_test_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a small in-memory PDF with one page per string in pages_text."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def make_empty_pdf_bytes(num_pages: int = 2) -> bytes:
    """Build a PDF with pages that have no text at all (simulates a scan)."""
    doc = fitz.open()
    for _ in range(num_pages):
        doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ---------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------
def test_extracts_text_page_by_page():
    pdf_bytes = make_test_pdf_bytes(["Hello page one.", "Hello page two."])
    pages = load_pdf_pages(pdf_bytes)

    assert len(pages) == 2
    assert pages[0]["page"] == 1
    assert "Hello page one" in pages[0]["text"]
    assert pages[1]["page"] == 2


def test_page_count_matches():
    pdf_bytes = make_test_pdf_bytes(["A", "B", "C"])
    assert get_pdf_page_count(pdf_bytes) == 3


# ---------------------------------------------------------------------
# Empty document handling
# ---------------------------------------------------------------------
def test_empty_pdf_returns_no_pages():
    pdf_bytes = make_empty_pdf_bytes(num_pages=2)
    pages = load_pdf_pages(pdf_bytes)
    assert pages == []


def test_create_chunks_with_no_pages_returns_empty_list():
    assert create_chunks([]) == []


# ---------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------
def test_clean_text_collapses_whitespace():
    dirty = "This   has\t\tweird   spacing.\n\n\n\nAnd extra blank lines."
    cleaned = clean_text(dirty)
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_clean_pages_drops_empty_pages():
    pages = [
        {"page": 1, "text": "Real content here."},
        {"page": 2, "text": "   \n\n  "},  # effectively empty
    ]
    cleaned = clean_pages(pages)
    assert len(cleaned) == 1
    assert cleaned[0]["page"] == 1


# ---------------------------------------------------------------------
# Chunking and metadata
# ---------------------------------------------------------------------
def test_every_chunk_has_required_metadata():
    pages = [
        {"page": 1, "text": "Sentence one. " * 100},
        {"page": 2, "text": "Sentence two. " * 100},
    ]
    chunks = create_chunks(pages)

    assert len(chunks) > 0
    required_keys = {"chunk_id", "text", "start_page", "end_page", "word_count", "char_count"}
    for chunk in chunks:
        assert required_keys.issubset(chunk.keys())
        assert chunk["start_page"] is not None
        assert chunk["end_page"] is not None
        assert chunk["start_page"] <= chunk["end_page"]


def test_single_page_chunk_has_matching_start_and_end_page():
    pages = [{"page": 5, "text": "Short single-page content."}]
    chunks = create_chunks(pages)

    assert len(chunks) == 1
    assert chunks[0]["start_page"] == 5
    assert chunks[0]["end_page"] == 5


def test_validate_chunk_raises_on_missing_keys():
    incomplete_chunk = {"chunk_id": 1, "text": "hi"}  # missing page/word/char info
    try:
        _validate_chunk(incomplete_chunk)
        assert False, "Expected ValueError for incomplete chunk metadata"
    except ValueError:
        pass  # expected


def test_chunk_ids_are_sequential():
    pages = [{"page": 1, "text": "Word " * 500}]
    chunks = create_chunks(pages)
    ids = [c["chunk_id"] for c in chunks]
    assert ids == list(range(1, len(chunks) + 1))
