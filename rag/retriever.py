"""Retriever: query -> embed -> vector search -> prompt-ready context string."""
from __future__ import annotations

from typing import Optional

from core.config import Settings
from rag.embeddings import Embedder
from rag.vector_store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, settings: Settings):
        self.embedder, self.store, self.settings = embedder, store, settings

    def retrieve(self, query: str, k: Optional[int] = None, doc_ids: Optional[list[str]] = None) -> list[RetrievedChunk]:
        if not query or not query.strip() or self.store.count() == 0:
            return []
        vec = self.embedder.embed([query])[0]
        return self.store.query(vec, k or self.settings.retrieval_top_k, doc_ids)

    @staticmethod
    def format_context(chunks: list[RetrievedChunk], max_chars: int = 6000) -> str:
        """`[source: file.pdf p.3]` blocks, truncated at a block boundary to max_chars."""
        blocks, used = [], 0
        for c in chunks:
            block = f"[source: {c.filename} p.{c.page}]\n{c.text}"
            if used + len(block) > max_chars:
                if not blocks:                       # always return something useful
                    blocks.append(block[:max_chars])
                break
            blocks.append(block)
            used += len(block) + 2
        return "\n\n".join(blocks)
