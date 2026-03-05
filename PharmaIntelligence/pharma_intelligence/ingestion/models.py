"""
models.py
---------
Core data structures for the document ingestion layer.

Two primary types are defined:

- DocumentMetadata : structured metadata captured at ingestion time.
- Document         : a fully ingested document with raw text and metadata.
- DocumentChunk    : a contiguous text window produced by the chunker, with
                     back-references to its parent Document.

All types use Python dataclasses with full type annotations to make
the data contract explicit and IDE-friendly.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# DocumentMetadata
# ---------------------------------------------------------------------------

@dataclass
class DocumentMetadata:
    """
    Structured metadata captured when a document is ingested.

    Attributes
    ----------
    filename          : Original filename, e.g. "trial_report_2024.pdf".
    file_path         : Absolute path to the source file on disk.
    file_type         : Lowercase extension without the dot, e.g. "pdf".
    document_length   : Total number of characters in the extracted raw text.
    ingestion_timestamp : UTC datetime at which the document was ingested.
    """

    filename: str
    file_path: str
    file_type: str
    document_length: int
    ingestion_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """
    Represents a single ingested document.

    A Document is the primary unit produced by the ingestion pipeline.
    It carries both the raw extracted text and the associated metadata.
    It does NOT contain embeddings or retrieval artefacts – those belong
    to downstream stages.

    Attributes
    ----------
    id       : Unique document identifier (UUID string, auto-generated).
    filename : Human-readable filename (mirrors metadata.filename).
    path     : Absolute path to the source file (mirrors metadata.file_path).
    metadata : Full DocumentMetadata instance.
    raw_text : Complete extracted plain-text content of the document.
    """

    filename: str
    path: str
    metadata: DocumentMetadata
    raw_text: str

    # Auto-generated stable identifier – callers may override for testing.
    id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __repr__(self) -> str:
        preview = self.raw_text[:80].replace("\n", " ")
        return (
            f"Document(id={self.id!r}, filename={self.filename!r}, "
            f"length={self.metadata.document_length}, preview={preview!r})"
        )


# ---------------------------------------------------------------------------
# DocumentChunk
# ---------------------------------------------------------------------------

@dataclass
class DocumentChunk:
    """
    A contiguous text segment produced by chunking a Document.

    Chunks are the unit passed to the retrieval / embedding stage.
    Each chunk retains full provenance so that downstream components
    can trace a retrieved passage back to its source document and
    exact position within that document.

    Attributes
    ----------
    chunk_id       : Unique identifier for this chunk (UUID string).
    document_id    : ID of the parent Document.
    chunk_index    : Zero-based sequential index of this chunk within
                     the document (useful for ordering / display).
    text           : The extracted text content of this chunk.
    start_position : Character offset (inclusive) within raw_text where
                     this chunk begins.
    end_position   : Character offset (exclusive) within raw_text where
                     this chunk ends.  end_position - start_position == len(text).
    """

    document_id: str
    chunk_index: int
    text: str
    start_position: int
    end_position: int

    # Auto-generated stable identifier.
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return (
            f"DocumentChunk(chunk_id={self.chunk_id!r}, "
            f"document_id={self.document_id!r}, "
            f"index={self.chunk_index}, "
            f"pos=[{self.start_position}:{self.end_position}], "
            f"preview={preview!r})"
        )
