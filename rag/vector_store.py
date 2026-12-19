"""ChromaDB wrapper: one persistent cosine collection named `documents`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import chromadb

from core.exceptions import AppError
from rag.ingestion import Chunk

COLLECTION = "documents"


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    score: float            # cosine similarity in [-1, 1]; higher = more similar
    filename: str
    page: int
    doc_id: str
    chunk_index: int = 0


class VectorStore:
    def __init__(self, path: Any = None, client: Optional[Any] = None):
        """Pass `path` for persistence, or an explicit `client` (e.g. chromadb.EphemeralClient() in tests)."""
        if client is None:
            if path is None:
                raise AppError("VectorStore needs a path or a client")
            client = chromadb.PersistentClient(path=str(path))
        self.client = client
        self.col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def add_chunks(self, doc_id: str, filename: str, chunks: Sequence[Chunk],
                   embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise AppError("chunks and embeddings must have the same length")
        if not chunks:
            return
        self.col.add(ids=[f"{doc_id}:{c.chunk_index}" for c in chunks],
                     embeddings=[list(e) for e in embeddings],
                     documents=[c.text for c in chunks],
                     metadatas=[{"doc_id": doc_id, "filename": filename, "page": c.page_number,
                                 "chunk_index": c.chunk_index} for c in chunks])

    def query(self, embedding: Sequence[float], k: int = 5, doc_ids: Optional[list[str]] = None) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0 or k < 1:
            return []
        where = None
        if doc_ids:
            where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": list(doc_ids)}}
        res = self.col.query(query_embeddings=[list(embedding)], n_results=min(k, total), where=where,
                             include=["documents", "metadatas", "distances"])
        out = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append(RetrievedChunk(text=text, score=1.0 - float(dist), filename=meta["filename"],
                                      page=int(meta["page"]), doc_id=meta["doc_id"],
                                      chunk_index=int(meta.get("chunk_index", 0))))
        return out

    def delete_document(self, doc_id: str) -> None:
        self.col.delete(where={"doc_id": doc_id})

    def count(self, doc_id: Optional[str] = None) -> int:
        if doc_id is None:
            return self.col.count()
        return len(self.col.get(where={"doc_id": doc_id}, include=[])["ids"])
