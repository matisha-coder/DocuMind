"""
text_processor.py
------------------
Responsible for two things:

1. Cleaning raw page text (light touch only).
2. Splitting the cleaned text into overlapping chunks using LangChain's
   RecursiveCharacterTextSplitter, while ALWAYS attaching correct
   start_page / end_page metadata to every chunk.

Why we track page numbers through chunking (design note):
    LangChain's splitter works on plain strings — it knows nothing about
    "pages". To keep page metadata accurate even when a chunk spans two
    pages, we first concatenate all page texts into one big string while
    recording the character range that each page occupies inside it.
    After splitting, we look up where each chunk's text starts and ends
    inside that big string, and translate those character offsets back
    into page numbers. This is what guarantees every chunk gets a valid
    start_page and end_page — the bug from before (`KeyError: 'start_page'`)
    happened because page metadata was attached loosely, after the fact,
    instead of being derived directly from character offsets like this.
"""

import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Separator inserted between pages in the concatenated text. It is
# distinctive enough that it won't collide with normal PDF content.
PAGE_JOIN = "\n\n"


def clean_text(text: str) -> str:
    """
    Basic, non-aggressive cleaning:
    - collapse runs of whitespace/tabs into a single space
    - collapse 3+ blank lines into a max of 2
    - strip leading/trailing whitespace
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_pages(pages: list[dict]) -> list[dict]:
    """
    Clean each page's text and drop any page that becomes empty after
    cleaning (this is our "ignore empty pages" rule).
    """
    cleaned = []
    for p in pages:
        cleaned_text = clean_text(p["text"])
        if cleaned_text:
            cleaned.append({"page": p["page"], "text": cleaned_text})
    return cleaned


def _build_page_index(pages: list[dict]) -> tuple[str, list[dict]]:
    """
    Concatenate all page texts into one string, and record the character
    offset range each page occupies within that string.

    Returns:
        full_text: the concatenated string
        page_ranges: list of {"page": int, "start": int, "end": int}
                     where full_text[start:end] is exactly that page's text
    """
    full_text_parts = []
    page_ranges = []
    cursor = 0

    for p in pages:
        page_text = p["text"]
        start = cursor
        end = start + len(page_text)
        page_ranges.append({"page": p["page"], "start": start, "end": end})

        full_text_parts.append(page_text)
        cursor = end + len(PAGE_JOIN)
        full_text_parts.append(PAGE_JOIN)

    full_text = "".join(full_text_parts)
    return full_text, page_ranges


def _pages_for_offset_range(start_idx: int, end_idx: int, page_ranges: list[dict]) -> tuple[int, int]:
    """
    Given a [start_idx, end_idx) character range in the concatenated text,
    figure out which page(s) it falls in and return (start_page, end_page).

    Falls back to the nearest known page if the exact offset couldn't be
    matched (this can happen right at a page-boundary separator), so we
    NEVER return None here — every chunk gets a real page number.
    """
    matching_pages = [
        pr["page"] for pr in page_ranges
        if pr["end"] > start_idx and pr["start"] < end_idx
    ]

    if matching_pages:
        return min(matching_pages), max(matching_pages)

    # Fallback: pick the closest page by start offset (guards against
    # edge cases at the very start/end of the document).
    closest = min(page_ranges, key=lambda pr: abs(pr["start"] - start_idx))
    return closest["page"], closest["page"]


def create_chunks(pages: list[dict]) -> list[dict]:
    """
    Split cleaned page text into overlapping chunks, each carrying
    complete, validated metadata.

    Returns a list of dicts, each guaranteed to contain:
        chunk_id, text, start_page, end_page, word_count, char_count
    """
    if not pages:
        return []

    full_text, page_ranges = _build_page_index(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(full_text)

    chunks = []
    search_from = 0

    for i, chunk_text in enumerate(raw_chunks):
        # Find where this chunk lives in the full text so we can map it
        # to page numbers. Search forward from the last found position
        # (minus overlap) so overlapping chunks are still located correctly.
        idx = full_text.find(chunk_text, max(0, search_from - CHUNK_OVERLAP))
        if idx == -1:
            # Extremely defensive fallback — should not normally happen.
            idx = full_text.find(chunk_text)
            if idx == -1:
                idx = search_from

        start_idx = idx
        end_idx = idx + len(chunk_text)
        search_from = end_idx

        start_page, end_page = _pages_for_offset_range(start_idx, end_idx, page_ranges)

        chunk = {
            "chunk_id": i + 1,
            "text": chunk_text,
            "start_page": start_page,
            "end_page": end_page,
            "word_count": len(chunk_text.split()),
            "char_count": len(chunk_text),
        }
        _validate_chunk(chunk)
        chunks.append(chunk)

    return chunks


REQUIRED_CHUNK_KEYS = {"chunk_id", "text", "start_page", "end_page", "word_count", "char_count"}


def _validate_chunk(chunk: dict) -> None:
    """
    Make sure a chunk has every required key with a sane value.
    Raises ValueError early (at creation time) instead of letting a
    malformed chunk silently reach the UI later, which is what caused
    the original `KeyError: 'start_page'` bug.
    """
    missing = REQUIRED_CHUNK_KEYS - chunk.keys()
    if missing:
        raise ValueError(f"Chunk {chunk.get('chunk_id')} is missing required keys: {missing}")

    if not chunk["text"].strip():
        raise ValueError(f"Chunk {chunk['chunk_id']} has empty text.")

    if chunk["start_page"] is None or chunk["end_page"] is None:
        raise ValueError(f"Chunk {chunk['chunk_id']} has missing page numbers.")

    if chunk["start_page"] > chunk["end_page"]:
        raise ValueError(f"Chunk {chunk['chunk_id']} has start_page > end_page.")
