
"""Retriever: query -> embed -> vector search -> prompt-ready context."""
from __future__ import annotations

from typing import Optional

from core.config import Settings
from rag.vector_store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(
        self,
        embedder,
        store: VectorStore,
        settings: Settings,
    ):
        self.embedder = embedder
        self.store = store
        self.settings = settings

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip():
            return []

        if self.store.count() == 0:
            return []

        if hasattr(self.embedder, "embed_query"):
            vector = self.embedder.embed_query(query)
        else:
            # Keep compatibility with test doubles and older embedders.
            vector = self.embedder.embed([query])[0]

        return self.store.query(
            vector,
            k or self.settings.retrieval_top_k,
            doc_ids,
        )

    @staticmethod
    def format_context(
        chunks: list[RetrievedChunk],
        max_chars: int = 6000,
    ) -> str:
        """Format retrieved source blocks within a character limit."""
        blocks = []
        used = 0

        for chunk in chunks:
            block = (
                f"[source: {chunk.filename} p.{chunk.page}]\n"
                f"{chunk.text}"
            )

            if used + len(block) > max_chars:
                if not blocks:
                    blocks.append(block[:max_chars])
                break

            blocks.append(block)
            used += len(block) + 2

        return "\n\n".join(blocks)
