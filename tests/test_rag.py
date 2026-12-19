"""Embeddings (fake HTTP session), vector store and retriever."""
import pytest
import requests

from core.exceptions import AppError, LLMConnectionError, LLMError, ModelNotAvailableError
from rag.embeddings import BATCH_SIZE, OllamaEmbedder
from rag.ingestion import Chunk
from rag.retriever import Retriever
from tests.conftest import FakeEmbedder


class Resp:
    def __init__(self, data=None, status=200):
        self.data, self.status_code = data or {}, status
    def json(self): return self.data
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(str(self.status_code))


class Session:
    def __init__(self, *posts): self.posts, self.sent = list(posts), []
    def post(self, url, json=None, timeout=None):
        self.sent.append((url, json))
        r = self.posts.pop(0)
        if isinstance(r, Exception): raise r
        return r


def emb(settings, session):
    return OllamaEmbedder(settings, session, sleep=lambda s: None)


# ---- embedder -----------------------------------------------------------------------------------
def test_embed_batches_and_endpoint(settings):
    n = BATCH_SIZE + 3
    s = Session(Resp({"embeddings": [[0.1, 0.2]] * BATCH_SIZE}), Resp({"embeddings": [[0.1, 0.2]] * 3}))
    out = emb(settings, s).embed([f"t{i}" for i in range(n)])
    assert len(out) == n and len(s.sent) == 2
    assert s.sent[0][0].endswith("/api/embed") and s.sent[0][1]["model"] == settings.embedding_model
    assert len(s.sent[0][1]["input"]) == BATCH_SIZE


def test_embed_validation_errors(settings):
    assert emb(settings, Session()).embed([]) == []
    with pytest.raises(LLMError):
        emb(settings, Session()).embed(["ok", "  "])
    with pytest.raises(LLMError):                                   # wrong count
        emb(settings, Session(*[Resp({"embeddings": [[1.0]]})] * 2)).embed(["a", "b"])
    with pytest.raises(LLMError):                                   # empty vector
        emb(settings, Session(*[Resp({"embeddings": [[]]})] * 2)).embed(["a"])
    with pytest.raises(LLMError):                                   # inconsistent dims across batches
        emb(settings, Session(Resp({"embeddings": [[1.0, 2.0]] * BATCH_SIZE}),
                              Resp({"embeddings": [[1.0]]}))).embed(["x"] * (BATCH_SIZE + 1))


def test_embed_errors_map_to_app_errors(settings):
    with pytest.raises(ModelNotAvailableError) as e:
        emb(settings, Session(Resp(status=404))).embed(["a"])
    assert "ollama pull nomic-embed-text" in str(e.value)
    with pytest.raises(LLMConnectionError):
        emb(settings, Session(*[requests.exceptions.ConnectionError()] * 2)).embed(["a"])
    ok = Session(requests.exceptions.ConnectionError(), Resp({"embeddings": [[1.0]]}))
    assert emb(settings, ok).embed(["a"]) == [[1.0]]               # retry then success


# ---- vector store + retriever -------------------------------------------------------------------
def _load(store, fe, doc_id, name, texts):
    chunks = [Chunk(i, i + 1, t) for i, t in enumerate(texts)]
    store.add_chunks(doc_id, name, chunks, fe.embed(texts))


def test_semantic_retrieval_ranks_relevant_chunk_first(store, settings):
    fe = FakeEmbedder()
    _load(store, fe, "d1", "algo.pdf", ["binary trees and graph traversal algorithms",
                                        "relational databases use SQL queries and joins",
                                        "tcp ip networking protocols and routing"])
    r = Retriever(fe, store, settings)
    top = r.retrieve("how do SQL joins work in databases", k=2)
    assert top[0].text.startswith("relational databases") and top[0].filename == "algo.pdf" and top[0].page == 2
    assert top[0].score >= top[1].score
    assert store.count() == 3 and store.count("d1") == 3 and store.count("nope") == 0


def test_filter_by_doc_and_delete(store, settings):
    fe = FakeEmbedder()
    _load(store, fe, "a", "a.pdf", ["alpha topic about trees"])
    _load(store, fe, "b", "b.pdf", ["beta topic about trees"])
    r = Retriever(fe, store, settings)
    assert {c.doc_id for c in r.retrieve("trees", k=5)} == {"a", "b"}
    assert {c.doc_id for c in r.retrieve("trees", k=5, doc_ids=["b"])} == {"b"}
    assert {c.doc_id for c in r.retrieve("trees", k=5, doc_ids=["a", "b"])} == {"a", "b"}
    store.delete_document("a")
    assert store.count() == 1 and r.retrieve("trees", doc_ids=["a"]) == []


def test_empty_store_and_blank_query(store, settings):
    r = Retriever(FakeEmbedder(), store, settings)
    assert r.retrieve("anything") == [] and r.retrieve("   ") == []


def test_mismatched_lengths_rejected(store):
    with pytest.raises(AppError):
        store.add_chunks("d", "f.pdf", [Chunk(0, 1, "x")], [])


def test_format_context_and_truncation(store, settings):
    fe = FakeEmbedder()
    _load(store, fe, "d", "f.pdf", ["x" * 50, "y" * 50])
    chunks = Retriever(fe, store, settings).retrieve("x", k=2)
    ctx = Retriever.format_context(chunks)
    assert "[source: f.pdf p." in ctx
    short = Retriever.format_context(chunks, max_chars=80)
    assert short.count("[source:") == 1
    assert len(Retriever.format_context(chunks, max_chars=20)) <= 20
