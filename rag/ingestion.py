"""PDF ingestion front half of the RAG pipeline: hash -> extract -> clean -> chunk.

Responsibility: turn a PDF file into page-referenced text chunks, ready for
embedding (rag/embeddings.py) and storage (rag/vector_store.py).
Dependencies: pypdf only. No LLM, no database (keeps it unit-testable).
Uploaded documents are UNTRUSTED input: this module only extracts text, it never
interprets it. Prompt-injection defence lives in the prompt layer.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from core.exceptions import DocumentError


@dataclass(frozen=True)
class PageText:
    page_number: int          # 1-based
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_index: int          # position within the document
    page_number: int          # 1-based source page (chunks never span pages)
    text: str
    metadata: dict = field(default_factory=dict)


def sha256_file(path: Union[str, Path], block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def extract_pdf_pages(path: Union[str, Path], max_mb: int = 25) -> list[PageText]:
    """Return non-empty pages. Raises DocumentError for missing/oversized/corrupt/encrypted/empty PDFs."""
    p = Path(path)
    if not p.is_file():
        raise DocumentError(f"File not found: {p.name}")
    if p.stat().st_size == 0:
        raise DocumentError(f"{p.name} is empty (0 bytes)")
    if p.stat().st_size > max_mb * 1024 * 1024:
        raise DocumentError(f"{p.name} exceeds the {max_mb} MB upload limit")
    try:
        reader = PdfReader(str(p))
        if reader.is_encrypted:
            raise DocumentError(f"{p.name} is password-protected; remove the password and retry")
        pages: list[PageText] = []
        for i, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append(PageText(i, text))
    except DocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        raise DocumentError(f"{p.name} is not a readable PDF: {exc}") from exc
    if not pages:
        raise DocumentError(f"{p.name} contains no extractable text (scanned image? OCR is not supported)")
    return pages


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalise whitespace, strip control chars, repair hyphenated line breaks."""
    text = _CTRL.sub(" ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # "exam-\nple" -> "example"
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_page_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy window split on whitespace boundaries with character overlap."""
    if size <= overlap:
        raise ValueError("chunk size must exceed overlap")
    if len(text) <= size:
        return [text]
    out, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start, end)           # avoid starting mid-word
        if 0 <= nxt < end:
            start = nxt + 1
    return out


def chunk_pages(pages: list[PageText], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in chunk_page_text(page.text, size, overlap):
            chunks.append(Chunk(len(chunks), page.page_number, piece))
    return chunks
