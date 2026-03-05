"""
test_extractors.py
------------------
Unit tests for the text extractor dispatcher (extractors.py).

PDF and DOCX tests require the optional dependencies pypdf / python-docx.
They are skipped automatically when those packages are not installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pharma_intelligence.ingestion.extractors import extract_text, supported_extensions


# ---------------------------------------------------------------------------
# TXT extraction
# ---------------------------------------------------------------------------

class TestTxtExtraction:
    def test_utf8_txt_file(self, tmp_path: Path):
        f = tmp_path / "sample.txt"
        f.write_text("Hello, world!\nSecond line.", encoding="utf-8")
        result = extract_text(f)
        assert "Hello, world!" in result
        assert "Second line." in result

    def test_latin1_fallback(self, tmp_path: Path):
        f = tmp_path / "legacy.txt"
        # Write a byte that is invalid UTF-8 but valid latin-1.
        f.write_bytes(b"Caf\xe9 menu\n")
        result = extract_text(f)
        assert "Caf" in result  # content extracted without crashing

    def test_empty_txt_file(self, tmp_path: Path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        result = extract_text(f)
        assert result == ""


# ---------------------------------------------------------------------------
# Markdown extraction (delegates to TXT extractor)
# ---------------------------------------------------------------------------

class TestMarkdownExtraction:
    def test_md_content_is_preserved(self, tmp_path: Path):
        md_content = "# Heading\n\nSome **bold** text.\n"
        f = tmp_path / "notes.md"
        f.write_text(md_content, encoding="utf-8")
        result = extract_text(f)
        # Markdown syntax should be preserved (not stripped).
        assert "# Heading" in result
        assert "**bold**" in result

    def test_md_file_extension_dispatches_correctly(self, tmp_path: Path):
        f = tmp_path / "readme.md"
        f.write_text("Markdown file.", encoding="utf-8")
        result = extract_text(f)
        assert result == "Markdown file."


# ---------------------------------------------------------------------------
# PDF extraction (optional – skipped if pypdf not installed)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    pytest.importorskip("pypdf", reason="pypdf not installed") is None,
    reason="pypdf not installed",
)
class TestPdfExtraction:
    def test_simple_pdf(self, tmp_path: Path):
        import pypdf
        from pypdf import PdfWriter

        # Build a minimal in-memory PDF with one text page.
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        pdf_path = tmp_path / "test.pdf"
        with open(pdf_path, "wb") as fh:
            writer.write(fh)
        # A blank page produces no text – just ensure no exception is raised.
        result = extract_text(pdf_path)
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# DOCX extraction (optional – skipped if python-docx not installed)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    pytest.importorskip("docx", reason="python-docx not installed") is None,
    reason="python-docx not installed",
)
class TestDocxExtraction:
    def test_simple_docx(self, tmp_path: Path):
        import docx

        doc = docx.Document()
        doc.add_paragraph("First paragraph.")
        doc.add_paragraph("Second paragraph.")
        docx_path = tmp_path / "test.docx"
        doc.save(str(docx_path))

        result = extract_text(docx_path)
        assert "First paragraph." in result
        assert "Second paragraph." in result


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

class TestExtractionErrors:
    def test_missing_file_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            extract_text(tmp_path / "nonexistent.txt")

    def test_unsupported_extension_raises_value_error(self, tmp_path: Path):
        f = tmp_path / "archive.zip"
        f.write_bytes(b"PK")  # dummy content
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_text(f)

    def test_unsupported_extension_lists_supported_types(self, tmp_path: Path):
        f = tmp_path / "file.xyz"
        f.write_text("data")
        with pytest.raises(ValueError) as exc_info:
            extract_text(f)
        # Error message should mention supported extensions.
        msg = str(exc_info.value)
        assert "pdf" in msg or "txt" in msg


# ---------------------------------------------------------------------------
# Supported extensions
# ---------------------------------------------------------------------------

class TestSupportedExtensions:
    def test_returns_frozenset(self):
        exts = supported_extensions()
        assert isinstance(exts, frozenset)

    def test_contains_expected_types(self):
        exts = supported_extensions()
        assert {"pdf", "txt", "docx", "md"}.issubset(exts)
