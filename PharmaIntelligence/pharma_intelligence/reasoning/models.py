"""
models.py  (reasoning layer)
-----------------------------
Output data structures for the answer generation layer.

These types represent the structured answer produced by the ReasoningEngine.
They carry:

  - EvidenceItem       : A single piece of evidence cited in the answer,
                         linked back to its source document and position.

  - SourceReference    : A deduplicated document-level citation (one per
                         document that contributed evidence).

  - AnswerResponse     : The complete structured answer returned to the
                         caller, containing summary, key findings, sources,
                         and per-evidence citations.

Design note
-----------
These types contain only plain Python scalars.  They do NOT import from the
retrieval, indexing, or ingestion layers, keeping the reasoning layer's
output clean and independently serialisable (e.g. to JSON for an API or UI).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


# ---------------------------------------------------------------------------
# EvidenceItem
# ---------------------------------------------------------------------------

@dataclass
class EvidenceItem:
    """
    A single piece of cited evidence used to support the answer.

    This maps directly to a RetrievalResult chunk so that every claim in
    the answer can be traced back to an exact document passage.

    Attributes
    ----------
    chunk_id          : UUID of the source DocumentChunk.
    document_id       : UUID of the parent Document.
    document_filename : Human-readable filename.
    chunk_index       : Position of the chunk within its document.
    start_position    : Character offset (inclusive) of the chunk.
    end_position      : Character offset (exclusive) of the chunk.
    relevance_score   : Cosine similarity score from the retrieval stage.
    excerpt           : The full text of the chunk.
    """

    chunk_id: str
    document_id: str
    document_filename: str
    chunk_index: int
    start_position: int
    end_position: int
    relevance_score: float
    excerpt: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_filename": self.document_filename,
            "chunk_index": self.chunk_index,
            "start_position": self.start_position,
            "end_position": self.end_position,
            "relevance_score": round(self.relevance_score, 4),
            "excerpt": self.excerpt,
        }


# ---------------------------------------------------------------------------
# SourceReference
# ---------------------------------------------------------------------------

@dataclass
class SourceReference:
    """
    A document-level citation – one entry per unique source document.

    Deduplicated from the EvidenceItem list so that the UI can display a
    clean "Sources" section without repeating the same document name.

    Attributes
    ----------
    document_id       : UUID of the source Document.
    document_filename : Human-readable filename.
    chunk_count       : Number of chunks from this document that were cited.
    """

    document_id: str
    document_filename: str
    chunk_count: int = 1

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "document_filename": self.document_filename,
            "chunk_count": self.chunk_count,
        }


# ---------------------------------------------------------------------------
# AnswerResponse
# ---------------------------------------------------------------------------

@dataclass
class AnswerResponse:
    """
    The complete structured answer produced by the ReasoningEngine.

    This is the final output object delivered to the caller (API, UI, or
    downstream pipeline stage).  It contains:

      - The user's original query.
      - A concise evidence-grounded summary.
      - Structured key findings extracted by the model.
      - Document-level source citations.
      - Per-chunk evidence items with provenance.
      - Metadata about the generation process.

    Attributes
    ----------
    query              : The original natural language question.
    answer_summary     : A concise paragraph summarising the answer,
                         grounded in the retrieved evidence.
    key_findings       : Bullet-point style list of discrete findings.
    supporting_sources : Deduplicated list of source documents cited.
    supporting_evidence: Full list of evidence chunks used.
    model_name         : Name of the LLM used for generation.
    retrieval_count    : Number of evidence chunks passed to the model.
    generated_at       : UTC timestamp of answer generation.
    raw_model_output   : The unprocessed string returned by the LLM,
                         preserved for debugging and auditability.
    """

    query: str
    answer_summary: str
    key_findings: list[str]
    supporting_sources: list[SourceReference]
    supporting_evidence: list[EvidenceItem]
    model_name: str
    retrieval_count: int
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    raw_model_output: str = ""

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict representation."""
        return {
            "query": self.query,
            "answer_summary": self.answer_summary,
            "key_findings": self.key_findings,
            "supporting_sources": [s.to_dict() for s in self.supporting_sources],
            "supporting_evidence": [e.to_dict() for e in self.supporting_evidence],
            "model_name": self.model_name,
            "retrieval_count": self.retrieval_count,
            "generated_at": self.generated_at.isoformat(),
        }

    def __repr__(self) -> str:
        summary_preview = self.answer_summary[:80].replace("\n", " ")
        return (
            f"AnswerResponse("
            f"query={self.query!r}, "
            f"findings={len(self.key_findings)}, "
            f"sources={len(self.supporting_sources)}, "
            f"evidence={len(self.supporting_evidence)}, "
            f"summary={summary_preview!r})"
        )
