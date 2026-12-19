"""PDF reader tool: read_document(filename, max_chars, page_start, page_end).

Reads a PDF previously saved in the documents folder and returns (truncated) text with
page markers. Path traversal is blocked: only a bare filename inside documents_dir is accepted.
Output is UNTRUSTED document content; the planner/agent must never treat it as instructions.
"""
from __future__ import annotations

from glob import escape as glob_escape
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from core.exceptions import DocumentError
from core.schemas import ToolResult
from rag.ingestion import extract_pdf_pages
from tools.base import Tool, ToolContext


class ReadDocumentArgs(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    max_chars: int = Field(default=6000, ge=200, le=50000)
    page_start: Optional[int] = Field(default=None, ge=1)
    page_end: Optional[int] = Field(default=None, ge=1)


class ReadDocumentTool(Tool):
    name = "read_document"
    description = "Extract text (with page numbers) from an uploaded PDF by filename."
    args_schema = ReadDocumentArgs

    def __init__(self, documents_dir: Path, max_mb: int = 25):
        self.documents_dir, self.max_mb = documents_dir.resolve(), max_mb

    def run(self, args: ReadDocumentArgs, ctx: ToolContext) -> ToolResult:
        name = Path(args.filename).name
        path = (self.documents_dir / name).resolve()
        if path.parent != self.documents_dir:
            raise DocumentError("Invalid document path")
        if not path.is_file():            # uploads are stored as "<id8>_<original name>"; match by original name
            matches = sorted((p for p in self.documents_dir.glob(f"*_{glob_escape(name)}") if p.is_file()),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            if matches:
                path = matches[0].resolve()
        pages = extract_pdf_pages(path, self.max_mb)
        lo, hi = args.page_start or 1, args.page_end or 10**9
        pages = [p for p in pages if lo <= p.page_number <= hi]
        if not pages:
            raise DocumentError("Requested page range contains no text")
        text = "\n".join(f"[page {p.page_number}]\n{p.text}" for p in pages)
        truncated = len(text) > args.max_chars
        return ToolResult(success=True,
                          summary=f"Read {len(pages)} page(s) from {path.name}" + (" (truncated)" if truncated else ""),
                          output={"filename": path.name, "pages": [p.page_number for p in pages],
                                  "text": text[:args.max_chars], "truncated": truncated})
