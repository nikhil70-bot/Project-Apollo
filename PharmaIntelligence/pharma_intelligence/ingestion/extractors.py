"""
extractors.py
-------------
Format-specific text extraction functions.

Each extractor accepts a file path and returns the plain-text content
of that file as a single Python string.  All formatting artefacts
(page headers, footnote marks, XML tags, etc.) are stripped so that
downstream chunking and retrieval operate on clean prose.

Supported formats
-----------------
- PDF   : extracted via pypdf (pure-Python, no external binaries needed)
- DOCX  : extracted via python-docx
- TXT   : read directly with the built-in open()
- MD    : treated as plain text (Markdown syntax is kept as-is so that
          section headings remain visible in chunks)

The public entry-point is ``extract_text(path)``, which dispatches to
the correct extractor based on the file extension.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _extract_pdf(path: Path) -> str:
    """
    Extract plain text from a PDF file using pypdf.

    Pages are joined with a single newline.  If a page contains no
    extractable text (e.g. a scanned image page) it is silently skipped.
    """
    try:
        import pypdf  # lazy import – not needed for non-PDF workloads
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to process PDF files.  "
            "Install it with: pip install pypdf"
        ) from exc

    pages: list[str] = []
    with open(path, "rb") as fh:
        reader = pypdf.PdfReader(fh)
        for page_num, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
                pages.append(text)
            except Exception:
                logger.warning("Could not extract text from page %d of %s", page_num, path)

    return "\n".join(pages)


# ---------------------------------------------------------------------------
# DOCX extraction
# ---------------------------------------------------------------------------

def _extract_docx(path: Path) -> str:
    """
    Extract plain text from a DOCX file using python-docx.

    Each paragraph is joined with a newline.  Tables are not traversed
    in this initial implementation but can be added without changing
    the public interface.
    """
    try:
        import docx  # python-docx exposes the 'docx' package
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to process DOCX files.  "
            "Install it with: pip install python-docx"
        ) from exc

    document = docx.Document(str(path))
    paragraphs = [para.text for para in document.paragraphs if para.text.strip()]
    return "\n".join(paragraphs)


# ---------------------------------------------------------------------------
# TXT extraction
# ---------------------------------------------------------------------------

def _extract_txt(path: Path) -> str:
    """
    Read a plain-text file and return its content.

    UTF-8 is attempted first; falls back to latin-1 to handle legacy files
    that may have windows-1252 characters.
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        logger.warning("UTF-8 decoding failed for %s – retrying with latin-1", path)
        return path.read_text(encoding="latin-1")


# ---------------------------------------------------------------------------
# Markdown extraction
# ---------------------------------------------------------------------------

def _extract_markdown(path: Path) -> str:
    """
    Read a Markdown file as plain text.

    Markdown syntax (headings, bold, links) is preserved intentionally so
    that section structure remains visible to the chunker and, eventually,
    to the retrieval stage.
    """
    return _extract_txt(path)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

# Map of lowercase extension → extractor function
_EXTRACTORS = {
    "pdf":  _extract_pdf,
    "docx": _extract_docx,
    "txt":  _extract_txt,
    "md":   _extract_markdown,
}


def extract_text(path: str | Path) -> str:
    """
    Extract plain text from a document file.

    This is the single public function callers should use.  It dispatches
    to the correct format-specific extractor based on the file extension.

    Parameters
    ----------
    path : str or Path
        Absolute or relative path to the document file.

    Returns
    -------
    str
        Extracted plain text.  Never returns None; an empty document
        returns an empty string.

    Raises
    ------
    ValueError
        If the file extension is not supported.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = path.suffix.lstrip(".").lower()
    extractor = _EXTRACTORS.get(ext)

    if extractor is None:
        supported = ", ".join(sorted(_EXTRACTORS.keys()))
        raise ValueError(
            f"Unsupported file type '.{ext}' for file '{path.name}'.  "
            f"Supported types: {supported}"
        )

    logger.debug("Extracting text from %s (type=%s)", path.name, ext)
    return extractor(path)


def supported_extensions() -> frozenset[str]:
    """Return the set of file extensions this module can handle."""
    return frozenset(_EXTRACTORS.keys())
