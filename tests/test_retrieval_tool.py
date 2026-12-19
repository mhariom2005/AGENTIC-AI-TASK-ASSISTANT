from rag.retriever import Retriever
from services.document_service import DocumentService
from database.repositories import DocumentRepository
from tests.conftest import FakeEmbedder
from tools.base import ToolContext
from tools.retrieval_tool import SearchDocumentsTool


def test_search_documents_tool(db, store, settings, make_pdf):
    fe = FakeEmbedder()
    docs = DocumentService(DocumentRepository(db), fe, store, settings)
    docs.ingest(make_pdf("a.pdf", pages=[("Dynamic programming and memoization",)]), "a.pdf")
    docs.ingest(make_pdf("b.pdf", pages=[("Computer networks and routing",)]), "b.pdf")
    tool = SearchDocumentsTool(Retriever(fe, store, settings), docs)
    r = tool.invoke({"query": "memoization dynamic programming", "top_k": 1})
    assert r.success and r.output["chunks"][0]["filename"] == "a.pdf" and "a.pdf p.1" in r.summary
    assert "[source: a.pdf" in r.output["context"]
    scoped = tool.invoke({"query": "routing", "filename": "b.pdf"})
    assert {c["filename"] for c in scoped.output["chunks"]} == {"b.pdf"}
    missing = tool.invoke({"query": "x", "filename": "nope.pdf"})
    assert not missing.success and "nope.pdf" in missing.error


def test_read_document_finds_file_by_original_name(db, store, settings, make_pdf):
    from tools.document_reader import ReadDocumentTool
    docs = DocumentService(DocumentRepository(db), FakeEmbedder(), store, settings)
    docs.ingest(make_pdf("syl.pdf", pages=[("Unit 1 Arrays",)]), "syl.pdf")
    r = ReadDocumentTool(settings.documents_dir).invoke({"filename": "syl.pdf"})
    assert r.success and "Unit 1 Arrays" in r.output["text"]
