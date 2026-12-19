"""search_documents tool: semantic search over uploaded PDFs. Output is UNTRUSTED document text."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from core.schemas import ToolResult
from rag.retriever import Retriever
from tools.base import Tool, ToolContext


class SearchDocumentsArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    filename: Optional[str] = Field(default=None, max_length=255)


class SearchDocumentsTool(Tool):
    name = "search_documents"
    description = "Semantic search over uploaded PDFs; returns the most relevant passages with file and page."
    args_schema = SearchDocumentsArgs

    def __init__(self, retriever: Retriever, document_service):
        self.retriever, self.documents = retriever, document_service

    def run(self, args: SearchDocumentsArgs, ctx: ToolContext) -> ToolResult:
        doc_ids = None
        if args.filename:
            doc_ids = [d["id"] for d in self.documents.list() if d["filename"] == args.filename]
            if not doc_ids:
                return ToolResult(success=False, error=f"No uploaded document named '{args.filename}'")
        chunks = self.retriever.retrieve(args.query, args.top_k, doc_ids)
        refs = sorted({f"{c.filename} p.{c.page}" for c in chunks})
        return ToolResult(success=True,
                          summary=f"Found {len(chunks)} passage(s)" + (f": {', '.join(refs)}" if refs else ""),
                          output={"chunks": [{"text": c.text, "filename": c.filename, "page": c.page,
                                              "score": round(c.score, 4)} for c in chunks],
                                  "context": self.retriever.format_context(chunks)})
