import pytest

from core.exceptions import DocumentError, DuplicateDocumentError, LLMConnectionError, NotFoundError
from database.repositories import DocumentRepository
from services.document_service import DocumentService
from tests.conftest import FakeEmbedder


@pytest.fixture
def svc(db, store, settings):
    return DocumentService(DocumentRepository(db), FakeEmbedder(), store, settings)


def test_ingest_success_stores_everything(svc, make_pdf, store, settings):
    p = make_pdf("notes.pdf", pages=[("Trees and graphs",), ("SQL joins",)])
    doc = svc.ingest(p, "notes.pdf")
    assert doc["page_count"] == 2 and doc["chunk_count"] == 2
    assert store.count(doc["id"]) == 2
    assert (settings.documents_dir / f"{doc['id'][:8]}_notes.pdf").is_file()
    assert [d["filename"] for d in svc.list()] == ["notes.pdf"]


def test_ingest_from_bytes_and_name_sanitised(svc, make_pdf):
    doc = svc.ingest(make_pdf().read_bytes(), "../../evil name!.pdf")
    assert "/" not in doc["filename"] and doc["filename"].endswith(".pdf") and ".." not in doc["filename"]


def test_duplicate_upload_not_reembedded(svc, make_pdf, store):
    p = make_pdf()
    svc.ingest(p, "a.pdf")
    calls = svc.embedder.calls
    with pytest.raises(DuplicateDocumentError):
        svc.ingest(p, "copy.pdf")
    assert svc.embedder.calls == calls and len(svc.list()) == 1 and store.count() == 1
    assert len(list(svc.settings.documents_dir.glob("*.pdf"))) == 1      # duplicate file cleaned up


def test_corrupt_pdf_leaves_no_trace(svc, tmp_path, store, settings):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(DocumentError):
        svc.ingest(bad, "bad.pdf")
    assert svc.list() == [] and store.count() == 0 and not list(settings.documents_dir.glob("*.pdf"))


def test_rejects_non_pdf_missing_and_empty_names(svc, tmp_path):
    for name in ("notes.txt", "", ".pdf"):
        with pytest.raises(DocumentError):
            svc.ingest(b"x", name)
    with pytest.raises(DocumentError):
        svc.ingest(tmp_path / "missing.pdf", "missing.pdf")


def test_rollback_when_embedder_fails(db, store, settings, make_pdf):
    svc = DocumentService(DocumentRepository(db), FakeEmbedder(fail=True), store, settings)
    with pytest.raises(LLMConnectionError):
        svc.ingest(make_pdf(), "a.pdf")
    assert svc.list() == [] and store.count() == 0 and not list(settings.documents_dir.glob("*.pdf"))


def test_rollback_when_vector_store_fails(svc, make_pdf, monkeypatch, settings):
    def boom(*a, **k): raise RuntimeError("chroma down")
    monkeypatch.setattr(svc.store, "add_chunks", boom)
    with pytest.raises(RuntimeError):
        svc.ingest(make_pdf(), "a.pdf")
    assert svc.list() == [] and not list(settings.documents_dir.glob("*.pdf"))


def test_remove_deletes_vectors_row_and_file(svc, make_pdf, store, settings):
    doc = svc.ingest(make_pdf(), "a.pdf")
    svc.remove(doc["id"])
    assert svc.list() == [] and store.count() == 0 and not list(settings.documents_dir.glob("*.pdf"))
    with pytest.raises(NotFoundError):
        svc.remove(doc["id"])
