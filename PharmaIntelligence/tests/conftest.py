"""
conftest.py
-----------
Shared pytest fixtures for the PharmaIntelligence test suite.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from pharma_intelligence.ingestion.models import Document, DocumentChunk, DocumentMetadata
from pharma_intelligence.indexing.models import IndexedChunk


# ---------------------------------------------------------------------------
# Document / chunk fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_text() -> str:
    return (
        "The Phase 2 trial of XR-471 enrolled 120 patients. "
        "Primary endpoint was reduction in symptom score at week 12. "
        "Adverse events included nausea (15%), headache (10%), and fatigue (8%). "
        "The primary endpoint was met with statistical significance (p < 0.001). "
        "Pharmacokinetic data showed a mean half-life of 8.4 hours. "
        "Regulatory submission is planned for Q3 of the current year."
    )


@pytest.fixture
def sample_metadata(tmp_path: Path) -> DocumentMetadata:
    dummy_file = tmp_path / "test_doc.txt"
    dummy_file.write_text("placeholder")
    return DocumentMetadata(
        filename="test_doc.txt",
        file_path=str(dummy_file),
        file_type="txt",
        document_length=500,
        ingestion_timestamp=datetime.now(timezone.utc),
    )


@pytest.fixture
def sample_document(sample_text: str, sample_metadata: DocumentMetadata) -> Document:
    return Document(
        id=str(uuid.uuid4()),
        filename="test_doc.txt",
        path=sample_metadata.file_path,
        metadata=sample_metadata,
        raw_text=sample_text,
    )


@pytest.fixture
def sample_chunks(sample_document: Document) -> list[DocumentChunk]:
    """Three non-overlapping chunks for testing."""
    text = sample_document.raw_text
    third = len(text) // 3
    return [
        DocumentChunk(
            document_id=sample_document.id,
            chunk_index=0,
            text=text[:third],
            start_position=0,
            end_position=third,
        ),
        DocumentChunk(
            document_id=sample_document.id,
            chunk_index=1,
            text=text[third : 2 * third],
            start_position=third,
            end_position=2 * third,
        ),
        DocumentChunk(
            document_id=sample_document.id,
            chunk_index=2,
            text=text[2 * third :],
            start_position=2 * third,
            end_position=len(text),
        ),
    ]


EMBEDDING_DIM = 8  # tiny dimension for fast testing


@pytest.fixture
def sample_indexed_chunks(sample_chunks: list[DocumentChunk]) -> list[IndexedChunk]:
    """IndexedChunks with synthetic L2-normalised embeddings."""
    rng = np.random.default_rng(42)
    result = []
    for chunk in sample_chunks:
        vec = rng.random(EMBEDDING_DIM).astype(np.float32)
        vec /= np.linalg.norm(vec)  # L2-normalise
        result.append(IndexedChunk(chunk=chunk, embedding=vec, model_name="test-model"))
    return result
