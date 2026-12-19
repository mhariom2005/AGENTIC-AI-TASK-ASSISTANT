"""Document lifecycle: ingest (copy -> hash -> dedupe -> extract -> chunk -> embed -> store), remove, list.

Ingestion is all-or-nothing: if embedding or vector storage fails, the copied file, any stored chunks and the
DB row are removed again so no half-ingested document is ever visible.
"""
from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Union

from core.config import Settings
from core.exceptions import DocumentError, DuplicateDocumentError
from database.repositories import DocumentRepository
from rag.embeddings import Embedder
from rag.ingestion import chunk_pages, extract_pdf_pages, sha256_file
from rag.vector_store import VectorStore

logger = logging.getLogger(__name__)
_SAFE = re.compile(r"[^\w\-. ]")


class DocumentService:
    def __init__(self, doc_repo: DocumentRepository, embedder: Embedder, store: VectorStore, settings: Settings):
        self.docs, self.embedder, self.store, self.settings = doc_repo, embedder, store, settings

    def ingest(self, path_or_bytes: Union[str, Path, bytes], filename: str) -> dict[str, Any]:
        name = _SAFE.sub("_", Path(filename or "").name).strip()
        if not name or name.startswith("."):
            raise DocumentError("Invalid file name")
        if not name.lower().endswith(".pdf"):
            raise DocumentError("Only PDF files are supported")
        self.settings.ensure_dirs()
        doc_id = str(uuid.uuid4())
        dest = self.settings.documents_dir / f"{doc_id[:8]}_{name}"       # unique on disk, readable
        if isinstance(path_or_bytes, (bytes, bytearray)):
            if len(path_or_bytes) > self.settings.max_upload_mb * 1024 * 1024:
                raise DocumentError(f"{name} exceeds the {self.settings.max_upload_mb} MB upload limit")
            dest.write_bytes(bytes(path_or_bytes))
        else:
            src = Path(path_or_bytes)
            if not src.is_file():
                raise DocumentError(f"File not found: {src.name}")
            shutil.copyfile(src, dest)
        try:
            file_hash = sha256_file(dest)
            existing = self.docs.get_by_hash(file_hash)
            if existing:
                raise DuplicateDocumentError(f"'{existing['filename']}' was already uploaded (no re-embedding done)")
            pages = extract_pdf_pages(dest, self.settings.max_upload_mb)
            chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
            vectors = self.embedder.embed([c.text for c in chunks])
            self.store.add_chunks(doc_id, name, chunks, vectors)
            return self.docs.add(name, file_hash, str(dest), page_count=len(pages), chunk_count=len(chunks), doc_id=doc_id)
        except Exception:
            self._cleanup(doc_id, dest)
            raise

    def _cleanup(self, doc_id: str, path: Path) -> None:
        try:
            self.store.delete_document(doc_id)
        except Exception:                                  # noqa: BLE001 - best effort, original error re-raised
            logger.exception("Rollback: could not delete vectors for %s", doc_id)
        path.unlink(missing_ok=True)

    def remove(self, doc_id: str) -> None:
        row = self.docs.get(doc_id)                        # NotFoundError if missing
        self.store.delete_document(doc_id)
        self.docs.delete(doc_id)
        if row.get("stored_path"):
            Path(row["stored_path"]).unlink(missing_ok=True)

    def list(self) -> list[dict[str, Any]]:
        return self.docs.list()

    def filenames(self) -> list[str]:
        return [d["filename"] for d in self.docs.list()]
