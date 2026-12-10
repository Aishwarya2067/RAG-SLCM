"""PDF processing and data ingestion for RAG-SLCM (Member 1).

Flow: PDF -> text per page -> cleaned text -> overlapping chunks with metadata.

Install:  pip install pymupdf
Run:      python ingestion.py lecture1.pdf lecture2.pdf
"""

import io
import os
import re
import sys
import unicodedata

try:
    import pymupdf  # PyMuPDF (preferred)
except ImportError:
    # Happens when PyMuPDF is not installed or its compiled library is blocked
    # by a security policy (Windows Application Control). Use pure-Python pypdf.
    pymupdf = None
    from pypdf import PdfReader
    print("Warning: PyMuPDF unavailable, using pypdf instead.", file=sys.stderr)

CHUNK_SIZE = 600  # words per chunk
OVERLAP = 100     # words shared by neighbouring chunks


def clean_text(text):
    """Remove unwanted characters and extra whitespace."""
    # NFKC turns ligatures such as "ﬁ" into normal letters "fi".
    text = unicodedata.normalize("NFKC", text)
    # Remove soft hyphens and zero-width characters.
    text = re.sub(r"[\u00ad\u200b-\u200d\ufeff]", "", text)
    # Rejoin words split across lines: "infor-\nmation" -> "information".
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    # Replace bullet symbols and control characters with a space.
    text = re.sub(r"[•▪●◦■□➢►\uf000-\uf0ff\x00-\x08\x0b-\x1f\x7f]", " ", text)
    # Collapse all spaces, tabs and newlines into single spaces.
    return re.sub(r"\s+", " ", text).strip()


def _page_texts(source, name):
    """Return the raw text of every page as a list of strings."""
    try:
        if pymupdf is not None:
            if isinstance(source, bytes):
                doc = pymupdf.open(stream=source, filetype="pdf")
            else:
                doc = pymupdf.open(source)
            with doc:
                if not doc.is_pdf:
                    raise ValueError(f"{name} is not a PDF")
                if doc.needs_pass:
                    raise ValueError(f"{name} is password protected")
                return [page.get_text("text", sort=True) for page in doc]

        reader = PdfReader(io.BytesIO(source) if isinstance(source, bytes) else source)
        if reader.is_encrypted:
            raise ValueError(f"{name} is password protected")
        return [page.extract_text() or "" for page in reader.pages]
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Could not open {name}: {error}") from error


def extract_pages(source, document_name=None):
    """Read a PDF and return [{"page": 1, "text": "..."}, ...].

    source: a file path, or the raw bytes of an uploaded file.
    """
    label = document_name or source
    pages = []
    for number, raw in enumerate(_page_texts(source, label), start=1):
        text = clean_text(raw)
        if text:
            pages.append({"page": number, "text": text})
        else:
            # Usually a scanned page or an image-only slide (needs OCR).
            print(f"Warning: no text on page {number} of {label}", file=sys.stderr)
    return pages


def chunk_pages(pages, document_name, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Split one document into overlapping word chunks.

    Chunks may cross page boundaries (slides have very few words per page),
    so we remember which page every word came from.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    words = [(word, p["page"]) for p in pages for word in p["text"].split()]
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        # If only a tiny tail is left, add it to this chunk.
        if len(words) - end < overlap:
            end = len(words)

        window = words[start:end]
        page_numbers = sorted({page for _, page in window})
        chunks.append({
            "chunk_id": f"{document_name}::{len(chunks)}",
            "text": " ".join(word for word, _ in window),
            "source": document_name,
            "page": page_numbers[0],  # single page number (used by vector_store.py)
            "pages": page_numbers,
            "page_start": page_numbers[0],
            "page_end": page_numbers[-1],
            "word_count": len(window),
        })

        if end == len(words):
            break
        start = end - overlap  # step back to create the overlap

    return chunks


def process_pdf(source, document_name=None):
    """Full pipeline for one PDF. Pass document_name when source is bytes."""
    if document_name is None:
        if isinstance(source, bytes):
            raise ValueError("document_name is required for uploaded bytes")
        document_name = os.path.basename(source)

    pages = extract_pages(source, document_name)
    return chunk_pages(pages, document_name)


def process_pdfs(paths):
    """Process several PDFs. A bad file is reported and skipped."""
    all_chunks = []
    for path in paths:
        try:
            all_chunks.extend(process_pdf(path))
        except ValueError as error:
            print(f"Skipped: {error}", file=sys.stderr)
    return all_chunks


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python ingestion.py file1.pdf [file2.pdf ...]")

    result = process_pdfs(sys.argv[1:])
    print(f"Created {len(result)} chunks")
    for chunk in result:
        print(f"{chunk['chunk_id']} | pages {chunk['page_start']}-{chunk['page_end']} "
              f"| {chunk['word_count']} words | {chunk['text'][:60]}...")