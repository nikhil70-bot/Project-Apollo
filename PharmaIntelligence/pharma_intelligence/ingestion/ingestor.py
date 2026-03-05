"""
ingestor.py
-----------
Public API for the document ingestion pipeline.

This module is the main entry-point.  It orchestrates:

  1. Discovery   – walk a directory and identify supported document files.
  2. Extraction  – delegate to extractors.py to obtain raw text.
  3. Modelling   – wrap extracted text and metadata into Document objects.
  4. Chunking    – delegate to chunker.py to produce DocumentChunk objects.

Two functions are exposed as the primary public interface:

  ``ingest_file(path, config)``
      Ingest a single file and return a Document.

  ``ingest_directory(directory, config)``
      Ingest all supported files in a directory tree and return a
      tuple of (documents, chunks).

Both functions are intentionally stateless – they do not persist anything
to disk or to a database.  Persistence is the responsibility of the
downstream storage layer (not yet implemented).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from .chunker import ChunkConfig, chunk_document
from .extractors import extract_text, supported_extensions
from .models import Document, DocumentChunk, DocumentMetadata

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single-file ingestion
# ---------------------------------------------------------------------------

def ingest_file(
    path: str | Path,
) -> Document:
    """
    Ingest a single document file and return a Document object.

    The function:
      - validates that the file exists and has a supported extension
      - extracts raw text via the appropriate extractor
      - records metadata (filename, path, type, length, timestamp)
      - returns a fully populated Document

    Note: this function does NOT produce chunks.  Call ``chunk_document``
    separately, or use ``ingest_directory`` which handles both in one pass.

    Parameters
    ----------
    path : Path to the document file.

    Returns
    -------
    Document
        A populated Document instance with raw text and metadata.

    Raises
    ------
    FileNotFoundError : If the file does not exist.
    ValueError        : If the file extension is not supported.
    RuntimeError      : If text extraction fails for any other reason.
    """
    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lstrip(".").lower()
    if ext not in supported_extensions():
        raise ValueError(
            f"Unsupported file type '.{ext}' for '{path.name}'.  "
            f"Supported: {sorted(supported_extensions())}"
        )

    logger.info("Ingesting file: %s", path.name)

    # --- Text extraction ---------------------------------------------------
    try:
        raw_text = extract_text(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to extract text from '{path}': {exc}") from exc

    # --- Metadata assembly -------------------------------------------------
    metadata = DocumentMetadata(
        filename=path.name,
        file_path=str(path),
        file_type=ext,
        document_length=len(raw_text),
        ingestion_timestamp=datetime.now(timezone.utc),
    )

    # --- Document construction ---------------------------------------------
    document = Document(
        filename=path.name,
        path=str(path),
        metadata=metadata,
        raw_text=raw_text,
    )

    logger.debug(
        "Ingested '%s' – %d characters, id=%s",
        document.filename,
        metadata.document_length,
        document.id,
    )

    return document


# ---------------------------------------------------------------------------
# Directory ingestion
# ---------------------------------------------------------------------------

def ingest_directory(
    directory: str | Path,
    chunk_config: ChunkConfig | None = None,
    recursive: bool = True,
) -> tuple[list[Document], list[DocumentChunk]]:
    """
    Ingest all supported documents within a directory.

    The function:
      - walks the directory (optionally recursively)
      - ingests each supported file as a Document
      - produces DocumentChunks for every Document
      - returns both collections

    Files with unsupported extensions are silently skipped.
    Files that fail extraction are logged as warnings and skipped so that
    one bad file does not abort the entire batch.

    Parameters
    ----------
    directory    : Path to the directory containing documents.
    chunk_config : ChunkConfig controlling chunk size and overlap.
                   Defaults to ChunkConfig() if not provided.
    recursive    : If True (default), walk subdirectories as well.
                   Set to False to process only the top-level directory.

    Returns
    -------
    tuple[list[Document], list[DocumentChunk]]
        - documents : All successfully ingested Document objects.
        - chunks    : All DocumentChunk objects derived from those documents.

    Raises
    ------
    NotADirectoryError : If ``directory`` does not point to a directory.
    """
    directory = Path(directory).resolve()

    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    if chunk_config is None:
        chunk_config = ChunkConfig()

    # Determine which files to process based on supported extensions.
    exts = supported_extensions()
    glob_pattern = "**/*" if recursive else "*"
    candidate_paths = [
        p for p in directory.glob(glob_pattern)
        if p.is_file() and p.suffix.lstrip(".").lower() in exts
    ]

    logger.info(
        "Found %d candidate file(s) in '%s'",
        len(candidate_paths),
        directory,
    )

    documents: list[Document] = []
    chunks: list[DocumentChunk] = []

    for file_path in sorted(candidate_paths):
        # --- Attempt ingestion ---------------------------------------------
        try:
            document = ingest_file(file_path)
        except Exception as exc:
            logger.warning("Skipping '%s': %s", file_path.name, exc)
            continue

        documents.append(document)

        # --- Chunk the document --------------------------------------------
        file_chunks = chunk_document(document, chunk_config)
        chunks.extend(file_chunks)

        logger.debug(
            "Chunked '%s' → %d chunk(s)",
            document.filename,
            len(file_chunks),
        )

    logger.info(
        "Ingestion complete – %d document(s), %d chunk(s) total",
        len(documents),
        len(chunks),
    )

    return documents, chunks
