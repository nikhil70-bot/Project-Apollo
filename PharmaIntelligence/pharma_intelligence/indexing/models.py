"""
models.py  (indexing layer)
---------------------------
Data structures for the vector indexing layer.

Two types are defined here:

- IndexedChunk   : A DocumentChunk that has been paired with its embedding
                   vector.  This is the unit that flows from the embedder
                   into the vector index.

- VectorIndexEntry : The fully-denormalized record stored inside the index.
                   It contains all provenance fields needed for retrieval
                   without requiring further joins back to the ingestion layer.

Both types are kept in this module so that the indexing layer has no
circular dependency on the ingestion layer – it only imports the
`DocumentChunk` dataclass from there.

No FAISS or numpy types appear in this file; those live in index.py
and embedder.py respectively, keeping this module importable without
any ML dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import numpy as np

# Import DocumentChunk purely for typing.  The indexing layer treats the
# ingestion layer as an upstream data source, never the reverse.
from pharma_intelligence.ingestion.models import DocumentChunk


# ---------------------------------------------------------------------------
# IndexedChunk
# ---------------------------------------------------------------------------

@dataclass
class IndexedChunk:
    """
    A DocumentChunk paired with its dense vector embedding.

    This is the intermediate object produced by the Embedder and consumed
    by the VectorIndex.  It bridges the ingestion and indexing layers.

    Attributes
    ----------
    chunk      : The source DocumentChunk (includes text, positions, ids).
    embedding  : A 1-D numpy float32 array of shape (embedding_dim,).
                 The vector must already be L2-normalised if cosine similarity
                 is required (the Embedder is responsible for this).
    model_name : Name of the embedding model used to produce the vector.
                 Stored for reproducibility.
    """

    chunk: DocumentChunk
    embedding: np.ndarray
    model_name: str

    def __repr__(self) -> str:
        return (
            f"IndexedChunk(chunk_id={self.chunk.chunk_id!r}, "
            f"model={self.model_name!r}, "
            f"embedding_shape={self.embedding.shape})"
        )


# ---------------------------------------------------------------------------
# VectorIndexEntry
# ---------------------------------------------------------------------------

@dataclass
class VectorIndexEntry:
    """
    A fully-denormalized entry stored in the vector index.

    All provenance fields are stored alongside the vector so that a
    retrieval result carries everything needed to:
      - display the excerpt to the user
      - link back to the original document
      - show the position within the document

    The retrieval module will receive a list of VectorIndexEntry objects
    ranked by relevance; it never needs to look anything up elsewhere.

    Attributes
    ----------
    chunk_id         : Unique identifier of the source DocumentChunk (UUID).
    document_id      : Unique identifier of the parent Document (UUID).
    document_filename: Human-readable filename of the source document.
    chunk_index      : Zero-based position of this chunk within its document.
    start_position   : Character offset (inclusive) within the document's
                       raw_text where this chunk begins.
    end_position     : Character offset (exclusive) where this chunk ends.
    text             : The full text content of the chunk.
    embedding        : The dense vector for this chunk (float32 ndarray).
    model_name       : The embedding model that produced this vector.
    indexed_at       : UTC timestamp of when this entry was added to the index.
    """

    chunk_id: str
    document_id: str
    document_filename: str
    chunk_index: int
    start_position: int
    end_position: int
    text: str
    embedding: np.ndarray
    model_name: str
    indexed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_indexed_chunk(
        cls,
        indexed_chunk: IndexedChunk,
        document_filename: str,
    ) -> "VectorIndexEntry":
        """
        Construct a VectorIndexEntry from an IndexedChunk plus the
        document filename (which is not stored on DocumentChunk).
        """
        c = indexed_chunk.chunk
        return cls(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            document_filename=document_filename,
            chunk_index=c.chunk_index,
            start_position=c.start_position,
            end_position=c.end_position,
            text=c.text,
            embedding=indexed_chunk.embedding,
            model_name=indexed_chunk.model_name,
        )

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return (
            f"VectorIndexEntry(chunk_id={self.chunk_id!r}, "
            f"document={self.document_filename!r}, "
            f"index={self.chunk_index}, "
            f"pos=[{self.start_position}:{self.end_position}], "
            f"preview={preview!r})"
        )
