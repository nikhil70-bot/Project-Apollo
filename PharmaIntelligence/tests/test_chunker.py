"""
test_chunker.py
---------------
Unit tests for the text chunking pipeline (chunker.py).
"""

from __future__ import annotations

import pytest

from pharma_intelligence.ingestion.chunker import ChunkConfig, chunk_document
from pharma_intelligence.ingestion.models import Document, DocumentMetadata
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(text: str) -> Document:
    meta = DocumentMetadata(
        filename="test.txt",
        file_path="/tmp/test.txt",
        file_type="txt",
        document_length=len(text),
        ingestion_timestamp=datetime.now(timezone.utc),
    )
    return Document(filename="test.txt", path="/tmp/test.txt", metadata=meta, raw_text=text)


# ---------------------------------------------------------------------------
# ChunkConfig validation
# ---------------------------------------------------------------------------

class TestChunkConfigValidation:
    def test_negative_chunk_size_raises(self):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            ChunkConfig(chunk_size=0, chunk_overlap=0)

    def test_negative_overlap_raises(self):
        with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
            ChunkConfig(chunk_size=100, chunk_overlap=-1)

    def test_overlap_equals_size_raises(self):
        with pytest.raises(ValueError, match="chunk_overlap.*must be less than"):
            ChunkConfig(chunk_size=100, chunk_overlap=100)

    def test_overlap_greater_than_size_raises(self):
        with pytest.raises(ValueError, match="chunk_overlap.*must be less than"):
            ChunkConfig(chunk_size=50, chunk_overlap=80)

    def test_valid_config_no_overlap(self):
        cfg = ChunkConfig(chunk_size=500, chunk_overlap=0)
        assert cfg.chunk_size == 500
        assert cfg.chunk_overlap == 0

    def test_valid_config_with_overlap(self):
        cfg = ChunkConfig(chunk_size=1000, chunk_overlap=200)
        assert cfg.chunk_size == 1000
        assert cfg.chunk_overlap == 200


# ---------------------------------------------------------------------------
# Chunking behaviour
# ---------------------------------------------------------------------------

class TestChunkDocument:
    def test_empty_text_returns_no_chunks(self):
        doc = _make_doc("")
        chunks = chunk_document(doc, ChunkConfig(chunk_size=100, chunk_overlap=10))
        assert chunks == []

    def test_short_text_produces_single_chunk(self):
        doc = _make_doc("Hello world")
        chunks = chunk_document(doc, ChunkConfig(chunk_size=100, chunk_overlap=10))
        assert len(chunks) == 1
        assert chunks[0].text == "Hello world"
        assert chunks[0].chunk_index == 0
        assert chunks[0].start_position == 0
        assert chunks[0].end_position == len("Hello world")

    def test_exact_size_text_produces_single_chunk(self):
        text = "A" * 100
        doc = _make_doc(text)
        chunks = chunk_document(doc, ChunkConfig(chunk_size=100, chunk_overlap=10))
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_multiple_chunks_no_overlap(self):
        text = "X" * 300
        cfg = ChunkConfig(chunk_size=100, chunk_overlap=0)
        chunks = chunk_document(_make_doc(text), cfg)
        assert len(chunks) == 3
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
            assert len(chunk.text) == 100
            assert chunk.start_position == i * 100
            assert chunk.end_position == (i + 1) * 100

    def test_multiple_chunks_with_overlap(self):
        text = "Y" * 250
        cfg = ChunkConfig(chunk_size=100, chunk_overlap=20)
        chunks = chunk_document(_make_doc(text), cfg)
        # Window advances by 80 each step (100 - 20 = 80).
        # start positions: 0, 80, 160, 240
        assert chunks[0].start_position == 0
        assert chunks[1].start_position == 80
        assert chunks[2].start_position == 160
        # Overlap: tail of chunk n == head of chunk n+1
        assert chunks[0].text[-20:] == chunks[1].text[:20]

    def test_chunk_text_matches_document_slice(self):
        text = "The quick brown fox jumps over the lazy dog. " * 5
        cfg = ChunkConfig(chunk_size=80, chunk_overlap=15)
        doc = _make_doc(text)
        chunks = chunk_document(doc, cfg)
        for chunk in chunks:
            assert text[chunk.start_position : chunk.end_position] == chunk.text

    def test_chunk_document_ids_match_parent(self):
        doc = _make_doc("Sample text for document ID test. " * 10)
        chunks = chunk_document(doc, ChunkConfig(chunk_size=50, chunk_overlap=5))
        for chunk in chunks:
            assert chunk.document_id == doc.id

    def test_each_chunk_has_unique_chunk_id(self):
        doc = _make_doc("Data " * 100)
        chunks = chunk_document(doc, ChunkConfig(chunk_size=80, chunk_overlap=10))
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_default_config_used_when_none_passed(self):
        doc = _make_doc("Z" * 2000)
        chunks_default = chunk_document(doc)
        chunks_explicit = chunk_document(doc, ChunkConfig())
        assert len(chunks_default) == len(chunks_explicit)
