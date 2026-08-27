"""
pdf_loader.py
-------------
Responsible for ONE thing: turning an uploaded PDF into a list of
page-level text records.

We use PyMuPDF (imported as `fitz`) because it is fast, has no external
system dependencies (unlike some OCR-based tools), and gives us clean
page-by-page text extraction, which is exactly what we need to later
attach page numbers to chunks.
"""

import pymupdf as fitz  # PyMuPDF


def load_pdf_pages(file_bytes: bytes) -> list[dict]:
    """
    Extract text from a PDF, page by page.

    Args:
        file_bytes: raw bytes of the uploaded PDF file.

    Returns:
        A list of dicts, one per page that actually contains text:
        {
            "page": 1,          # 1-indexed page number (human friendly)
            "text": "..."       # raw extracted text for that page
        }

        Pages with no extractable text (e.g. blank pages, or pages that
        are pure images with no OCR layer) are skipped here. If the
        PDF has NO extractable text at all, this function returns [].
    """
    pages = []

    # PyMuPDF can open a PDF directly from bytes in memory, so we never
    # need to save the upload to disk just to read it.
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_index in range(len(doc)):
            page = doc[page_index]
            raw_text = page.get_text("text")

            if raw_text and raw_text.strip():
                pages.append({
                    "page": page_index + 1,  # humans count pages from 1
                    "text": raw_text,
                })

    return pages


def get_pdf_page_count(file_bytes: bytes) -> int:
    """Return the total number of pages in the PDF (including blank ones)."""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        return len(doc)
