"""
chunker.py
----------
Configurable text chunking for the document ingestion pipeline.

Chunking splits a Document's raw text into overlapping windows called
DocumentChunks.  Each chunk:

  - Has a configurable maximum size (in characters).
  - Overlaps with adjacent chunks to avoid losing context at boundaries.
  - Carries back-references to the parent Document and its exact character
    range within the original text.

Design notes
------------
The current strategy is a simple sliding-window character-based chunker.
This approach is intentionally straightforward so that:

  1. Behavior is easy to reason about and verify.
  2. It can be swapped for a sentence-aware or token-aware chunker later
     without changing the public interface.

To replace the strategy, implement a new function with the same signature
as ``chunk_document`` and update ``ingestor.py`` accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Document, DocumentChunk


# ---------------------------------------------------------------------------
# ChunkConfig
# ---------------------------------------------------------------------------

@dataclass
class ChunkConfig:
    """
    Configuration parameters for the chunking algorithm.

    Attributes
    ----------
    chunk_size    : Maximum number of characters in a single chunk.
                    Chunks near the end of a document may be shorter.
    chunk_overlap : Number of characters re-included from the previous
                    chunk's tail.  Must be strictly less than chunk_size.
                    Set to 0 to disable overlap.
    """

    chunk_size: int = 1000
    chunk_overlap: int = 200

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )


# ---------------------------------------------------------------------------
# Chunking implementation
# ---------------------------------------------------------------------------

def chunk_document(document: Document, config: ChunkConfig | None = None) -> list[DocumentChunk]:
    """
    Split a Document into a list of overlapping DocumentChunks.

    The algorithm uses a sliding window over the raw_text character buffer:

        window_start = 0
        window_end   = window_start + chunk_size
        next_start   = window_end   - chunk_overlap

    Each iteration produces one DocumentChunk.  The loop terminates when
    the window_start has passed the last character of the text.

    Parameters
    ----------
    document : Document
        The source document to be chunked.  Must have a non-empty raw_text.
    config   : ChunkConfig, optional
        Chunking parameters.  If omitted, defaults to ChunkConfig().

    Returns
    -------
    list[DocumentChunk]
        Ordered list of chunks.  The list is empty only if raw_text is empty.

    Notes
    -----
    - Chunk text is a direct slice of raw_text; no additional cleaning is
      performed here.
    - start_position and end_position are character offsets into raw_text,
      so ``document.raw_text[chunk.start_position:chunk.end_position]``
      always equals ``chunk.text``.
    """
    if config is None:
        config = ChunkConfig()

    text = document.raw_text
    if not text:
        return []

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    window_start = 0

    while window_start < len(text):
        # Determine the end of this chunk window (may be cut short at EOF).
        window_end = min(window_start + config.chunk_size, len(text))

        chunk_text = text[window_start:window_end]

        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=chunk_index,
            text=chunk_text,
            start_position=window_start,
            end_position=window_end,
        )
        chunks.append(chunk)

        # Advance the window.  If we have already reached the end of the
        # text, we must stop to avoid an infinite loop when overlap would
        # otherwise keep the window pinned at the same position.
        if window_end == len(text):
            break

        window_start = window_end - config.chunk_overlap
        chunk_index += 1

    return chunks
