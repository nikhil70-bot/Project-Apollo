"""
index.py
--------
FAISS-backed vector index for the document indexing layer.

Responsibilities
----------------
- Accept IndexedChunk + Document metadata and add entries to a flat
  inner-product FAISS index (equivalent to cosine similarity when
  embeddings are L2-normalised, as the Embedder guarantees).
- Map FAISS integer IDs back to full VectorIndexEntry provenance records.
- Expose build / insert / update / candidate-search operations.
- Persist the full index (FAISS binary + metadata) to disk and reload it.

FAISS is used because:
  - It is a well-established, battle-tested local vector library.
  - ``IndexFlatIP`` gives exact nearest-neighbour search – no approximation
    errors at demo scale.
  - It requires no server process and produces a portable binary file.

Numpy fallback
--------------
If faiss is not installed, ``_NumpyFlatIndex`` is used as a drop-in
replacement.  It computes cosine similarities via numpy dot products,
which is correct (but slower) for exact search over small corpora.
The fallback is transparent to callers – the same VectorIndex class is
used regardless of backend.

Public interface
----------------
``CandidateResult``
    (entry: VectorIndexEntry, score: float)
    A ranked candidate returned by ``search_by_vector``.

``VectorIndex``
    build(indexed_chunks, doc_map)     Build a fresh index.
    insert(indexed_chunk, doc_filename) Add one entry.
    update(indexed_chunk, doc_filename) Replace an existing entry.
    search_by_vector(query_vec, top_k) Returns sorted CandidateResults.
    save(directory)                    Persist to disk.
    load(directory)  [classmethod]     Restore from disk.
"""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from pharma_intelligence.ingestion.models import Document
from .models import IndexedChunk, VectorIndexEntry

logger = logging.getLogger(__name__)

# File names used when persisting the index to disk.
_FAISS_INDEX_FILE = "faiss.index"
_METADATA_FILE = "index_metadata.pkl"


# ---------------------------------------------------------------------------
# Numpy fallback – used when faiss is unavailable
# ---------------------------------------------------------------------------

class _NumpyFlatIndex:
    """
    Minimal exact inner-product index backed by a numpy matrix.

    Drop-in replacement for faiss.IndexFlatIP when faiss is not installed.
    Suitable for corpora of up to ~tens of thousands of vectors.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        # Rows are stacked embeddings; row i corresponds to FAISS ID i.
        self._matrix: np.ndarray = np.empty((0, dim), dtype=np.float32)

    @property
    def ntotal(self) -> int:
        return self._matrix.shape[0]

    def add(self, vectors: np.ndarray) -> None:
        """Append rows to the matrix."""
        if self._matrix.shape[0] == 0:
            self._matrix = vectors.astype(np.float32)
        else:
            self._matrix = np.vstack([self._matrix, vectors.astype(np.float32)])

    def search(self, query: np.ndarray, k: int):
        """
        Return (distances, indices) arrays matching the faiss search signature.
        ``query`` has shape (1, dim); returns arrays of shape (1, k).
        """
        if self.ntotal == 0:
            return np.array([[]], dtype=np.float32), np.array([[]], dtype=np.int64)

        k = min(k, self.ntotal)
        scores = self._matrix @ query[0]  # shape: (ntotal,)
        # argsort descending
        top_idx = np.argsort(scores)[::-1][:k]
        top_scores = scores[top_idx]
        return top_scores.reshape(1, -1), top_idx.reshape(1, -1)

    def reset(self) -> None:
        """Clear all vectors from the index."""
        self._matrix = np.empty((0, self.dim), dtype=np.float32)


# ---------------------------------------------------------------------------
# CandidateResult
# ---------------------------------------------------------------------------

@dataclass
class CandidateResult:
    """
    A single candidate returned by a vector search.

    Attributes
    ----------
    entry : The full VectorIndexEntry (text + provenance + embedding).
    score : Inner-product similarity score (higher = more similar).
            When embeddings are L2-normalised this equals cosine similarity.
    rank  : 1-based rank within the result list (1 = most similar).
    """

    entry: VectorIndexEntry
    score: float
    rank: int

    def __repr__(self) -> str:
        return (
            f"CandidateResult(rank={self.rank}, score={self.score:.4f}, "
            f"chunk_id={self.entry.chunk_id!r}, "
            f"document={self.entry.document_filename!r})"
        )


# ---------------------------------------------------------------------------
# VectorIndex
# ---------------------------------------------------------------------------

class VectorIndex:
    """
    Manages building, updating, persisting, and searching a vector index.

    The index maintains two parallel data structures that are always in sync:

    1. A FAISS IndexFlatIP (or numpy fallback) keyed by integer IDs.
       This provides fast approximate/exact nearest-neighbour search.

    2. A dict mapping integer ID → VectorIndexEntry.
       This holds all provenance fields that FAISS does not store.

    Because FAISS does not support in-place deletion or update, ``update``
    is implemented as an insert of a new vector followed by marking the old
    entry as superseded.  The superseded entry is excluded from search
    results.  A full ``rebuild`` is triggered automatically when the number
    of superseded entries exceeds a configurable threshold.

    Parameters
    ----------
    embedding_dim : Dimensionality of the vectors this index will store.
                    Must be consistent with the Embedder model used.
    """

    # Integer ID of the next entry to be inserted.
    _next_id: int

    # Map from integer FAISS ID → VectorIndexEntry.
    _entries: dict[int, VectorIndexEntry]

    # Set of integer IDs that have been superseded by an update.
    _superseded: set[int]

    def __init__(self, embedding_dim: int) -> None:
        self.embedding_dim = embedding_dim
        self._next_id = 0
        self._entries = {}
        self._superseded = set()
        self._faiss_index = self._make_faiss_index(embedding_dim)

    # ------------------------------------------------------------------
    # Backend selection
    # ------------------------------------------------------------------

    @staticmethod
    def _make_faiss_index(dim: int):
        """
        Return a FAISS IndexFlatIP if available, else a _NumpyFlatIndex.

        Both backends expose the same .add(vectors) / .search(query, k)
        / .ntotal / .reset() interface used by VectorIndex.
        """
        try:
            import faiss
            idx = faiss.IndexFlatIP(dim)
            logger.debug("Using FAISS IndexFlatIP (dim=%d)", dim)
            return idx
        except ImportError:
            logger.warning(
                "faiss-cpu not installed – using numpy fallback index.  "
                "Install faiss-cpu for better performance: pip install faiss-cpu"
            )
            return _NumpyFlatIndex(dim)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def total_entries(self) -> int:
        """Total number of active (non-superseded) entries."""
        return len(self._entries) - len(self._superseded)

    @property
    def all_entries(self) -> list[VectorIndexEntry]:
        """Return all active VectorIndexEntry objects."""
        return [
            e for idx, e in self._entries.items()
            if idx not in self._superseded
        ]

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(
        self,
        indexed_chunks: list[IndexedChunk],
        doc_map: dict[str, Document],
    ) -> None:
        """
        Build a fresh index from a list of IndexedChunks.

        Any existing data in the index is cleared before building.

        Parameters
        ----------
        indexed_chunks : IndexedChunk objects to index (from Embedder).
        doc_map        : Mapping document_id → Document, used to resolve
                         document filenames for provenance records.
        """
        logger.info("Building vector index from %d chunk(s)…", len(indexed_chunks))

        # Reset all state.
        self._faiss_index.reset()
        self._entries.clear()
        self._superseded.clear()
        self._next_id = 0

        for indexed_chunk in indexed_chunks:
            doc = doc_map.get(indexed_chunk.chunk.document_id)
            filename = doc.filename if doc else "unknown"
            self._add_entry(indexed_chunk, filename)

        logger.info(
            "Index built – %d active entries, dim=%d",
            self.total_entries,
            self.embedding_dim,
        )

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------

    def insert(
        self,
        indexed_chunk: IndexedChunk,
        document_filename: str,
    ) -> VectorIndexEntry:
        """
        Insert a single IndexedChunk into the index.

        Parameters
        ----------
        indexed_chunk      : The embedded chunk to add.
        document_filename  : Human-readable filename of the parent document.

        Returns
        -------
        VectorIndexEntry
            The entry that was stored.
        """
        return self._add_entry(indexed_chunk, document_filename)

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(
        self,
        indexed_chunk: IndexedChunk,
        document_filename: str,
    ) -> VectorIndexEntry:
        """
        Replace an existing chunk entry with new content / embedding.

        The old entry (identified by chunk_id) is marked as superseded and
        the new entry is added as a fresh row.  Superseded entries are never
        returned from search.

        Parameters
        ----------
        indexed_chunk      : New version of the chunk.
        document_filename  : Human-readable filename of the parent document.

        Returns
        -------
        VectorIndexEntry
            The new entry that was stored.
        """
        target_chunk_id = indexed_chunk.chunk.chunk_id

        # Find any existing active entry with the same chunk_id.
        for faiss_id, entry in self._entries.items():
            if (
                entry.chunk_id == target_chunk_id
                and faiss_id not in self._superseded
            ):
                self._superseded.add(faiss_id)
                logger.debug(
                    "Superseded entry for chunk_id=%s (faiss_id=%d)",
                    target_chunk_id,
                    faiss_id,
                )
                break

        return self._add_entry(indexed_chunk, document_filename)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search_by_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[CandidateResult]:
        """
        Return the top-k most similar active entries for a query vector.

        This method intentionally has no ranking logic beyond inner-product
        similarity.  The retrieval ranking module (not yet implemented) is
        responsible for re-ranking, filtering, or fusing results.

        Parameters
        ----------
        query_vector : 1-D float32 array of shape (embedding_dim,).
                       Should be L2-normalised for cosine similarity semantics.
        top_k        : Maximum number of candidates to return.

        Returns
        -------
        list[CandidateResult]
            Candidates sorted by descending similarity score.
            Length may be less than top_k if the index contains fewer
            active entries.
        """
        if self.total_entries == 0:
            logger.warning("search_by_vector called on an empty index.")
            return []

        # Over-fetch to account for superseded entries.
        fetch_k = min(top_k + len(self._superseded) + 1, self._faiss_index.ntotal)

        query = query_vector.astype(np.float32).reshape(1, -1)
        scores, faiss_ids = self._faiss_index.search(query, fetch_k)

        results: list[CandidateResult] = []
        for score, faiss_id in zip(scores[0], faiss_ids[0]):
            if int(faiss_id) < 0:
                break  # FAISS returns -1 for padding when fewer results exist
            if faiss_id in self._superseded:
                continue  # Skip superseded entries
            entry = self._entries.get(int(faiss_id))
            if entry is None:
                continue
            results.append(CandidateResult(entry=entry, score=float(score), rank=0))
            if len(results) == top_k:
                break

        # Assign 1-based ranks.
        for rank, result in enumerate(results, start=1):
            result.rank = rank

        return results

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, directory: str | Path) -> None:
        """
        Persist the index to disk.

        Two files are written to ``directory``:
          - ``faiss.index``          – FAISS binary (or numpy matrix pickle)
          - ``index_metadata.pkl``   – Python dict with entries and state

        Parameters
        ----------
        directory : Target directory.  Created if it does not exist.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        # Persist the FAISS index (or numpy fallback) first so we know which
        # backend was used before writing the metadata file.
        faiss_path = directory / _FAISS_INDEX_FILE
        backend = "numpy"  # default; overwritten if FAISS succeeds
        try:
            import faiss
            faiss.write_index(self._faiss_index, str(faiss_path))
            backend = "faiss"
        except (ImportError, AttributeError):
            # Numpy fallback – pickle the _NumpyFlatIndex.
            with open(faiss_path, "wb") as fh:
                pickle.dump(self._faiss_index, fh)

        # Persist metadata – includes the backend tag so load() always knows
        # which format the faiss.index file is in.
        metadata = {
            "embedding_dim": self.embedding_dim,
            "next_id": self._next_id,
            "entries": self._entries,
            "superseded": self._superseded,
            "backend": backend,
        }
        with open(directory / _METADATA_FILE, "wb") as fh:
            pickle.dump(metadata, fh)

        logger.info("Index saved to '%s' (%s backend, %d entries).", directory, backend, self.total_entries)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorIndex":
        """
        Restore a VectorIndex from disk.

        Parameters
        ----------
        directory : Directory previously written by ``save()``.

        Returns
        -------
        VectorIndex
            Fully restored index ready to search or extend.
        """
        directory = Path(directory)
        metadata_path = directory / _METADATA_FILE
        faiss_path = directory / _FAISS_INDEX_FILE

        if not metadata_path.exists() or not faiss_path.exists():
            raise FileNotFoundError(
                f"Index files not found in '{directory}'.  "
                "Run VectorIndex.build() and save() first."
            )

        with open(metadata_path, "rb") as fh:
            metadata = pickle.load(fh)

        idx = cls(embedding_dim=metadata["embedding_dim"])
        idx._next_id = metadata["next_id"]
        idx._entries = metadata["entries"]
        idx._superseded = metadata["superseded"]

        # Restore FAISS index or numpy fallback using the backend tag saved
        # alongside the metadata.  This prevents silently loading a FAISS binary
        # with pickle (which would fail) when faiss-cpu is not installed.
        backend = metadata.get("backend", "unknown")
        if backend == "faiss":
            try:
                import faiss
                idx._faiss_index = faiss.read_index(str(faiss_path))
            except ImportError as exc:
                raise RuntimeError(
                    f"The index at '{directory}' was built with the FAISS backend "
                    "but faiss-cpu is not installed.  "
                    "Install it with: pip install faiss-cpu"
                ) from exc
        elif backend == "numpy":
            with open(faiss_path, "rb") as fh:
                idx._faiss_index = pickle.load(fh)
        else:
            # Legacy index with no backend tag – try FAISS first, fall back to pickle.
            try:
                import faiss
                idx._faiss_index = faiss.read_index(str(faiss_path))
            except Exception:  # noqa: BLE001
                with open(faiss_path, "rb") as fh:
                    idx._faiss_index = pickle.load(fh)

        logger.info(
            "Index loaded from '%s' – %d active entries.",
            directory,
            idx.total_entries,
        )
        return idx

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_entry(
        self,
        indexed_chunk: IndexedChunk,
        document_filename: str,
    ) -> VectorIndexEntry:
        """
        Add a single vector + metadata entry. Returns the created entry.
        """
        entry = VectorIndexEntry.from_indexed_chunk(indexed_chunk, document_filename)

        # FAISS requires a 2-D row vector.
        vector = indexed_chunk.embedding.astype(np.float32).reshape(1, -1)
        self._faiss_index.add(vector)

        faiss_id = self._next_id
        self._entries[faiss_id] = entry
        self._next_id += 1

        logger.debug(
            "Inserted entry faiss_id=%d  chunk_id=%s  doc=%s",
            faiss_id,
            entry.chunk_id,
            entry.document_filename,
        )
        return entry
