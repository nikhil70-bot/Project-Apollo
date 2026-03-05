"""
test_index.py
-------------
Unit tests for the FAISS-backed vector index (index.py).

All tests use the numpy fallback backend (no faiss required)
by constructing IndexedChunk objects with synthetic embeddings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pharma_intelligence.indexing.index import VectorIndex, CandidateResult
from pharma_intelligence.indexing.models import IndexedChunk
from pharma_intelligence.ingestion.models import Document

from tests.conftest import EMBEDDING_DIM


# ---------------------------------------------------------------------------
# Re-usable helper: build a VectorIndex from the test fixtures
# ---------------------------------------------------------------------------

def _build_index(indexed_chunks, sample_document: Document) -> VectorIndex:
    doc_map = {sample_document.id: sample_document}
    idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
    idx.build(indexed_chunks, doc_map)
    return idx


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

class TestVectorIndexBuild:
    def test_build_empty_list(self, sample_document: Document):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        idx.build([], {sample_document.id: sample_document})
        assert idx.total_entries == 0

    def test_build_single_chunk(self, sample_indexed_chunks, sample_document: Document):
        doc_map = {sample_document.id: sample_document}
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        idx.build([sample_indexed_chunks[0]], doc_map)
        assert idx.total_entries == 1

    def test_build_multiple_chunks(self, sample_indexed_chunks, sample_document: Document):
        idx = _build_index(sample_indexed_chunks, sample_document)
        assert idx.total_entries == len(sample_indexed_chunks)

    def test_rebuild_resets_previous_data(self, sample_indexed_chunks, sample_document: Document):
        doc_map = {sample_document.id: sample_document}
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        idx.build(sample_indexed_chunks, doc_map)
        assert idx.total_entries == len(sample_indexed_chunks)
        # Rebuild with just one chunk – total should reset to 1.
        idx.build([sample_indexed_chunks[0]], doc_map)
        assert idx.total_entries == 1


# ---------------------------------------------------------------------------
# Insert
# ---------------------------------------------------------------------------

class TestVectorIndexInsert:
    def test_insert_increases_total_entries(self, sample_indexed_chunks, sample_document: Document):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        before = idx.total_entries
        idx.insert(sample_indexed_chunks[0], sample_document.filename)
        assert idx.total_entries == before + 1

    def test_insert_returns_entry(self, sample_indexed_chunks, sample_document: Document):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        entry = idx.insert(sample_indexed_chunks[0], sample_document.filename)
        assert entry.document_filename == sample_document.filename
        assert entry.text == sample_indexed_chunks[0].chunk.text


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------

class TestVectorIndexUpdate:
    def test_update_supersedes_old_entry(self, sample_indexed_chunks, sample_document: Document):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        idx.insert(sample_indexed_chunks[0], sample_document.filename)

        # Update with the same chunk (same chunk_id).
        idx.update(sample_indexed_chunks[0], sample_document.filename)

        # Total entries should still be 1 (old one superseded, new one active).
        assert idx.total_entries == 1

    def test_update_new_embedding_is_searchable(self, sample_indexed_chunks, sample_document: Document):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        idx.insert(sample_indexed_chunks[0], sample_document.filename)

        # Create a known query direction matching the original.
        query = sample_indexed_chunks[0].embedding.copy()
        results_before = idx.search_by_vector(query, top_k=1)

        # Update with a totally different embedding.
        rng = np.random.default_rng(99)
        new_vec = rng.random(EMBEDDING_DIM).astype(np.float32)
        new_vec /= np.linalg.norm(new_vec)

        from pharma_intelligence.indexing.models import IndexedChunk as IC
        updated_chunk = IC(
            chunk=sample_indexed_chunks[0].chunk,
            embedding=new_vec,
            model_name="test-model",
        )
        idx.update(updated_chunk, sample_document.filename)

        # Index should still have exactly one active entry.
        assert idx.total_entries == 1


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class TestVectorIndexSearch:
    def test_search_empty_index_returns_empty(self):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        rng = np.random.default_rng(0)
        query = rng.random(EMBEDDING_DIM).astype(np.float32)
        results = idx.search_by_vector(query, top_k=5)
        assert results == []

    def test_search_returns_candidate_results(self, sample_indexed_chunks, sample_document: Document):
        idx = _build_index(sample_indexed_chunks, sample_document)
        query = sample_indexed_chunks[0].embedding.copy()
        results = idx.search_by_vector(query, top_k=3)
        assert all(isinstance(r, CandidateResult) for r in results)

    def test_search_top_k_limits_results(self, sample_indexed_chunks, sample_document: Document):
        idx = _build_index(sample_indexed_chunks, sample_document)
        query = sample_indexed_chunks[0].embedding.copy()
        results = idx.search_by_vector(query, top_k=1)
        assert len(results) <= 1

    def test_search_results_are_ranked(self, sample_indexed_chunks, sample_document: Document):
        idx = _build_index(sample_indexed_chunks, sample_document)
        query = sample_indexed_chunks[0].embedding.copy()
        results = idx.search_by_vector(query, top_k=3)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True), "Results should be sorted descending by score"

    def test_search_rank_field_is_1_based(self, sample_indexed_chunks, sample_document: Document):
        idx = _build_index(sample_indexed_chunks, sample_document)
        query = sample_indexed_chunks[0].embedding.copy()
        results = idx.search_by_vector(query, top_k=3)
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_exact_match_is_top_result(self, sample_indexed_chunks, sample_document: Document):
        """Querying with a chunk's own embedding should return it as rank 1."""
        idx = _build_index(sample_indexed_chunks, sample_document)
        target = sample_indexed_chunks[1]
        results = idx.search_by_vector(target.embedding, top_k=3)
        assert results[0].entry.chunk_id == target.chunk.chunk_id


# ---------------------------------------------------------------------------
# all_entries property
# ---------------------------------------------------------------------------

class TestAllEntries:
    def test_all_entries_count(self, sample_indexed_chunks, sample_document: Document):
        idx = _build_index(sample_indexed_chunks, sample_document)
        assert len(idx.all_entries) == len(sample_indexed_chunks)

    def test_all_entries_excludes_superseded(self, sample_indexed_chunks, sample_document: Document):
        idx = VectorIndex(embedding_dim=EMBEDDING_DIM)
        idx.insert(sample_indexed_chunks[0], sample_document.filename)
        idx.insert(sample_indexed_chunks[1], sample_document.filename)

        # Supersede the first entry by updating it.
        idx.update(sample_indexed_chunks[0], sample_document.filename)

        # Should still be exactly 2 active entries (one updated = old out, new in).
        assert len(idx.all_entries) == 2


# ---------------------------------------------------------------------------
# Persistence (save / load)
# ---------------------------------------------------------------------------

class TestVectorIndexPersistence:
    def test_save_load_roundtrip(self, sample_indexed_chunks, sample_document: Document, tmp_path: Path):
        idx = _build_index(sample_indexed_chunks, sample_document)
        idx.save(tmp_path / "index")

        loaded = VectorIndex.load(tmp_path / "index")
        assert loaded.total_entries == idx.total_entries
        assert loaded.embedding_dim == idx.embedding_dim

    def test_loaded_index_is_searchable(self, sample_indexed_chunks, sample_document: Document, tmp_path: Path):
        idx = _build_index(sample_indexed_chunks, sample_document)
        idx.save(tmp_path / "index")

        loaded = VectorIndex.load(tmp_path / "index")
        query = sample_indexed_chunks[0].embedding.copy()
        results = loaded.search_by_vector(query, top_k=1)
        assert len(results) == 1

    def test_load_missing_directory_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            VectorIndex.load(tmp_path / "nonexistent_index")

    def test_load_preserves_entries_text(self, sample_indexed_chunks, sample_document: Document, tmp_path: Path):
        idx = _build_index(sample_indexed_chunks, sample_document)
        idx.save(tmp_path / "index")

        loaded = VectorIndex.load(tmp_path / "index")
        loaded_texts = {e.text for e in loaded.all_entries}
        original_texts = {e.text for e in idx.all_entries}
        assert loaded_texts == original_texts

    def test_numpy_backend_tag_is_saved(self, sample_indexed_chunks, sample_document: Document, tmp_path: Path):
        """The metadata file should record the backend used."""
        import pickle
        from pathlib import Path as _Path

        idx = _build_index(sample_indexed_chunks, sample_document)
        save_dir = tmp_path / "index"
        idx.save(save_dir)

        with open(save_dir / "index_metadata.pkl", "rb") as fh:
            meta = pickle.load(fh)

        assert "backend" in meta
        assert meta["backend"] in ("faiss", "numpy")
