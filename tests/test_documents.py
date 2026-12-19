"""PDF extraction/chunking tests (no LLM, no network). Generates real PDFs with reportlab."""
import tempfile
import unittest
from pathlib import Path

from core.exceptions import DocumentError
from rag.ingestion import (PageText, chunk_page_text, chunk_pages, clean_text, extract_pdf_pages, sha256_file)

try:
    from reportlab.pdfgen import canvas
except ImportError:  # reportlab is a test-only dependency
    canvas = None


def make_pdf(path: Path, pages: list[str]) -> None:
    c = canvas.Canvas(str(path))
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line); y -= 16
        c.showPage()
    c.save()


@unittest.skipIf(canvas is None, "reportlab not installed")
class TestExtraction(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(); self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_extracts_pages_with_numbers(self):
        f = self.d / "syl.pdf"
        make_pdf(f, ["Unit 1: Linear Algebra\nWeek 1", "Unit 2: Probability\nWeek 2"])
        pages = extract_pdf_pages(f)
        self.assertEqual([p.page_number for p in pages], [1, 2])
        self.assertIn("Probability", pages[1].text)

    def test_blank_page_skipped_but_numbering_preserved(self):
        f = self.d / "b.pdf"
        make_pdf(f, ["First", "", "Third"])
        self.assertEqual([p.page_number for p in extract_pdf_pages(f)], [1, 3])

    def test_error_cases(self):
        with self.assertRaises(DocumentError):
            extract_pdf_pages(self.d / "missing.pdf")
        empty = self.d / "e.pdf"; empty.write_bytes(b"")
        with self.assertRaises(DocumentError):
            extract_pdf_pages(empty)
        bad = self.d / "c.pdf"; bad.write_bytes(b"%PDF-1.4 this is garbage")
        with self.assertRaises(DocumentError):
            extract_pdf_pages(bad)
        blank = self.d / "blank.pdf"; make_pdf(blank, [""])
        with self.assertRaises(DocumentError):
            extract_pdf_pages(blank)

    def test_size_limit(self):
        f = self.d / "big.pdf"; make_pdf(f, ["x"])
        with self.assertRaises(DocumentError):
            extract_pdf_pages(f, max_mb=0)

    def test_hash_is_content_based(self):
        a, b = self.d / "a.pdf", self.d / "b.pdf"
        a.write_bytes(b"same"); b.write_bytes(b"same")
        self.assertEqual(sha256_file(a), sha256_file(b))


class TestCleanAndChunk(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(clean_text("exam-\nple   text\x00 here\n\n\n\nnext"), "example text here\n\nnext")

    def test_chunking_overlap_and_coverage(self):
        words = [f"w{i}" for i in range(400)]
        text = " ".join(words)
        chunks = chunk_page_text(text, 200, 40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        joined = " ".join(chunks)
        for w in ("w0", "w199", "w399"):
            self.assertIn(w, joined)
        self.assertTrue(chunks[0].split()[-1] in chunks[1])      # overlap present

    def test_chunks_keep_page_reference(self):
        pages = [PageText(1, "a " * 300), PageText(4, "short")]
        chunks = chunk_pages(pages, 200, 20)
        self.assertEqual({c.page_number for c in chunks}, {1, 4})
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_page_text("x" * 500, 100, 100)


if __name__ == "__main__":
    unittest.main()
