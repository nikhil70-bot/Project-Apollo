"""
schemas.py
----------
Pydantic models for the FastAPI request / response layer.

These are deliberately separate from the internal dataclasses in
pharma_intelligence.reasoning.models so that the API contract can evolve
independently (e.g. field renames, versioning) without touching the
core reasoning layer.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# /ask  –  answer endpoint
# ---------------------------------------------------------------------------

class EvidenceItemSchema(BaseModel):
    chunk_id: str
    document_id: str
    document_filename: str
    chunk_index: int
    start_position: int
    end_position: int
    relevance_score: float
    excerpt: str


class SourceReferenceSchema(BaseModel):
    document_id: str
    document_filename: str
    chunk_count: int


class AnswerResponseSchema(BaseModel):
    query: str
    answer_summary: str
    key_findings: list[str]
    supporting_sources: list[SourceReferenceSchema]
    supporting_evidence: list[EvidenceItemSchema]
    model_name: str
    retrieval_count: int
    generated_at: str


# ---------------------------------------------------------------------------
# /documents  –  document list endpoint
# ---------------------------------------------------------------------------

class DocumentSummarySchema(BaseModel):
    document_id: str
    filename: str
    chunk_count: int


class DocumentListSchema(BaseModel):
    documents: list[DocumentSummarySchema]
    total: int


# ---------------------------------------------------------------------------
# /document  –  full document content endpoint
# ---------------------------------------------------------------------------

class DocumentContentSchema(BaseModel):
    filename: str
    content: str
    character_count: int


# ---------------------------------------------------------------------------
# /health  –  health / status endpoint
# ---------------------------------------------------------------------------

class HealthSchema(BaseModel):
    status: str
    model_name: str
    index_size: int
    documents_directory: str
    ollama_available: bool
