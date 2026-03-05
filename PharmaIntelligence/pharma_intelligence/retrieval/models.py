"""
models.py  (retrieval layer)
-----------------------------
Data structures for the retrieval layer.

Two types are defined:

- RetrievalQuery  : Represents an interpreted user query, carrying the
                    original text and the derived embedding vector.
                    Keeping the embedding on the query object means callers
                    can inspect or reuse it without repeating the encode step.

- RetrievalResult : A single ranked evidence item returned by the retrieval
                    engine.  It is a clean, denormalized view of a
                    VectorIndexEntry, decorated with rank and score so that
                    downstream consumers (answer generation, UI) receive
                    everything they need in one object.

Design note
-----------
These types intentionally do NOT import anything from the indexing layer at
the type level.  ``RetrievalResult`` carries only plain Python scalars and
a numpy array for the embedding.  This means the retrieval layer can be used
independently of the full indexing stack (e.g. in tests with mock data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np


# ---------------------------------------------------------------------------
# RetrievalQuery
# ---------------------------------------------------------------------------

@dataclass
class RetrievalQuery:
    """
    A user query paired with its vector representation.

    Attributes
    ----------
    text            : The original natural language query string as entered
                      by the user.
    embedding       : The dense vector produced by embedding ``text``.
                      Shape: (embedding_dim,), dtype float32, L2-normalised.
    model_name      : Name of the embedding model used.
    created_at      : UTC timestamp when this query object was constructed.
    """

    text: str
    embedding: np.ndarray
    model_name: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __repr__(self) -> str:
        return (
            f"RetrievalQuery(text={self.text!r}, "
            f"model={self.model_name!r}, "
            f"embedding_shape={self.embedding.shape})"
        )


# ---------------------------------------------------------------------------
# RetrievalResult
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    """
    A single ranked evidence item returned by the retrieval engine.

    Every field needed by answer generation and the UI is present
    on this object – no further lookups are required.

    Attributes
    ----------
    rank             : 1-based position in the result list (1 = most relevant).
    score            : Cosine similarity between the query and this chunk
                       (inner product of L2-normalised vectors, range [0, 1]).
    chunk_id         : UUID of the source DocumentChunk.
    document_id      : UUID of the parent Document.
    document_filename: Human-readable name of the source document.
    chunk_index      : Zero-based positional index of this chunk within
                       its document.
    start_position   : Character offset (inclusive) of the chunk within
                       the document's raw text.
    end_position     : Character offset (exclusive) of the chunk within
                       the document's raw text.
    text             : Full text content of the chunk.
    """

    rank: int
    score: float
    chunk_id: str
    document_id: str
    document_filename: str
    chunk_index: int
    start_position: int
    end_position: int
    text: str

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def text_preview(self, max_chars: int = 120) -> str:
        """Return a truncated single-line preview of the chunk text."""
        preview = self.text[:max_chars].replace("\n", " ").strip()
        return preview + "…" if len(self.text) > max_chars else preview

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return (
            f"RetrievalResult(rank={self.rank}, score={self.score:.4f}, "
            f"document={self.document_filename!r}, "
            f"chunk_index={self.chunk_index}, "
            f"pos=[{self.start_position}:{self.end_position}], "
            f"preview={preview!r})"
        )
