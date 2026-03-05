"""
engine.py
---------
The retrieval engine: converts a natural language query into ranked evidence.

Workflow
--------
1. Embed the query string using the same Embedder / model used at index time.
2. Call VectorIndex.search_by_vector() to get raw CandidateResult objects.
3. Apply post-search guards (minimum score threshold, metadata completeness).
4. Map each surviving CandidateResult to a clean RetrievalResult.
5. Return the ranked list.

Public interface
----------------
``RetrievalConfig``
    Parameters controlling k, score threshold, and embedding model.

``RetrievalEngine``
    Main class.  Holds a loaded VectorIndex and an Embedder.

    retrieve(query: str, k: int | None) -> list[RetrievalResult]
        The primary entry-point.  Accepts plain text, returns ranked evidence.

    make_query(query_text: str) -> RetrievalQuery
        Lower-level helper: embed a query string and return a RetrievalQuery.

    search(query: RetrievalQuery, k: int) -> list[RetrievalResult]
        Lower-level helper: run vector search on a pre-embedded query.

Separation of concerns
-----------------------
This module imports from the indexing layer (VectorIndex, Embedder) and
produces RetrievalResult objects.  It knows nothing about answer generation,
language models, or the user interface.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pharma_intelligence.indexing.embedder import Embedder, EmbedderConfig
from pharma_intelligence.indexing.index import VectorIndex, CandidateResult
from .models import RetrievalQuery, RetrievalResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# RetrievalConfig
# ---------------------------------------------------------------------------

@dataclass
class RetrievalConfig:
    """
    Configuration parameters for the retrieval engine.

    Attributes
    ----------
    default_top_k       : Number of results to return when the caller does
                          not specify k explicitly.
    min_score_threshold : Candidates with a cosine similarity below this
                          value are filtered out before ranking.  Set to 0.0
                          to disable score-based filtering entirely.
    embedder_config     : EmbedderConfig forwarded to the Embedder.
                          Must use the same model_name as was used when the
                          index was built, otherwise scores will be meaningless.
    """

    default_top_k: int = 5
    min_score_threshold: float = 0.0
    embedder_config: EmbedderConfig = field(default_factory=EmbedderConfig)


# ---------------------------------------------------------------------------
# RetrievalEngine
# ---------------------------------------------------------------------------

class RetrievalEngine:
    """
    Converts natural language queries into ranked document evidence.

    Parameters
    ----------
    index  : A built (or loaded) VectorIndex.
    config : RetrievalConfig controlling k, score filtering, and embedding.
             Defaults to RetrievalConfig() if not provided.

    Typical usage
    -------------
    >>> engine = RetrievalEngine(index=my_index)
    >>> results = engine.retrieve("What were the adverse events?", k=5)
    >>> for r in results:
    ...     print(r.rank, r.score, r.document_filename, r.text[:80])
    """

    def __init__(
        self,
        index: VectorIndex,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.index = index
        self.config = config or RetrievalConfig()
        self._embedder = Embedder(config=self.config.embedder_config)

    # ------------------------------------------------------------------
    # Primary public entry-point
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-k most relevant document chunks for a text query.

        This is the single function that downstream consumers (answer
        generation, UI) should call.  It orchestrates embedding, vector
        search, filtering, and mapping in one step.

        Parameters
        ----------
        query : Natural language question or search phrase.
        k     : Maximum number of results to return.
                Defaults to ``config.default_top_k`` if omitted.

        Returns
        -------
        list[RetrievalResult]
            Ranked evidence items, most relevant first.
            May be shorter than k if the index is small or filtering
            removes candidates below the score threshold.
        """
        effective_k = k if k is not None else self.config.default_top_k

        if not query or not query.strip():
            logger.warning("retrieve() called with an empty query string.")
            return []

        if self.index.total_entries == 0:
            logger.warning("retrieve() called on an empty index.")
            return []

        retrieval_query = self.make_query(query)
        return self.search(retrieval_query, k=effective_k)

    # ------------------------------------------------------------------
    # Lower-level helpers
    # ------------------------------------------------------------------

    def make_query(self, query_text: str) -> RetrievalQuery:
        """
        Embed a query string and return a RetrievalQuery.

        Separating this step allows callers to inspect or cache the
        query embedding without repeating the encode call.

        Parameters
        ----------
        query_text : The natural language query to embed.

        Returns
        -------
        RetrievalQuery
            The query paired with its embedding vector.
        """
        logger.debug("Embedding query: %r", query_text[:80])
        embedding = self._embedder.embed_text(query_text)
        return RetrievalQuery(
            text=query_text,
            embedding=embedding,
            model_name=self.config.embedder_config.model_name,
        )

    def search(
        self,
        query: RetrievalQuery,
        k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Run vector search on a pre-embedded RetrievalQuery.

        Useful when the caller wants to reuse an already-computed embedding
        (e.g. to retry with a different k without re-encoding).

        Parameters
        ----------
        query : A RetrievalQuery with an already-computed embedding.
        k     : Maximum number of results.  Falls back to default_top_k.

        Returns
        -------
        list[RetrievalResult]
            Ranked and filtered evidence items.
        """
        effective_k = k if k is not None else self.config.default_top_k

        # --- Vector search ------------------------------------------------
        # Over-fetch slightly so that post-filtering leaves enough results.
        fetch_k = effective_k * 2
        candidates: list[CandidateResult] = self.index.search_by_vector(
            query_vector=query.embedding,
            top_k=fetch_k,
        )

        logger.debug(
            "Vector search returned %d candidate(s) for query %r",
            len(candidates),
            query.text[:60],
        )

        # --- Post-search filtering ----------------------------------------
        filtered = self._filter_candidates(candidates)

        # Trim to the requested k after filtering.
        filtered = filtered[:effective_k]

        # --- Map to RetrievalResult ---------------------------------------
        results = [
            self._to_retrieval_result(candidate, rank=rank)
            for rank, candidate in enumerate(filtered, start=1)
        ]

        logger.info(
            "retrieve(%r…) → %d result(s) (k=%d, threshold=%.2f)",
            query.text[:40],
            len(results),
            effective_k,
            self.config.min_score_threshold,
        )

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _filter_candidates(
        self,
        candidates: list[CandidateResult],
    ) -> list[CandidateResult]:
        """
        Apply post-search guards to remove low-quality candidates.

        Filters applied (in order):
        1. Score threshold  – drop candidates below min_score_threshold.
        2. Metadata guard   – drop candidates with missing required fields
                             (empty text, missing document_id, etc.).

        Superseded entries are already excluded by VectorIndex.search_by_vector;
        this layer adds application-level checks on top.

        Parameters
        ----------
        candidates : Raw CandidateResult list from the index.

        Returns
        -------
        list[CandidateResult]
            Surviving candidates, preserving input order (score-descending).
        """
        surviving: list[CandidateResult] = []

        for candidate in candidates:
            entry = candidate.entry

            # Guard 1: score threshold.
            if candidate.score < self.config.min_score_threshold:
                logger.debug(
                    "Filtered out chunk_id=%s (score=%.4f < threshold=%.4f)",
                    entry.chunk_id,
                    candidate.score,
                    self.config.min_score_threshold,
                )
                continue

            # Guard 2: required metadata fields must be non-empty.
            if not entry.chunk_id or not entry.document_id:
                logger.warning(
                    "Filtered out entry with missing chunk_id or document_id: %r",
                    entry,
                )
                continue

            if not entry.text or not entry.text.strip():
                logger.warning(
                    "Filtered out chunk_id=%s: empty text.", entry.chunk_id
                )
                continue

            if not entry.document_filename:
                logger.warning(
                    "Filtered out chunk_id=%s: missing document_filename.",
                    entry.chunk_id,
                )
                continue

            surviving.append(candidate)

        return surviving

    @staticmethod
    def _to_retrieval_result(
        candidate: CandidateResult,
        rank: int,
    ) -> RetrievalResult:
        """
        Map a CandidateResult from the indexing layer to a RetrievalResult.

        This is the boundary where indexing types are converted to retrieval
        types.  Downstream code works exclusively with RetrievalResult.
        """
        e = candidate.entry
        return RetrievalResult(
            rank=rank,
            score=candidate.score,
            chunk_id=e.chunk_id,
            document_id=e.document_id,
            document_filename=e.document_filename,
            chunk_index=e.chunk_index,
            start_position=e.start_position,
            end_position=e.end_position,
            text=e.text,
        )

    # ------------------------------------------------------------------
    # Factory: build an engine directly from a persisted index directory
    # ------------------------------------------------------------------

    @classmethod
    def from_index_directory(
        cls,
        index_directory: str | Path,
        config: RetrievalConfig | None = None,
    ) -> "RetrievalEngine":
        """
        Convenience factory: load a VectorIndex from disk and return a
        ready-to-use RetrievalEngine in one call.

        Parameters
        ----------
        index_directory : Path previously written by VectorIndex.save().
        config          : Optional RetrievalConfig.

        Returns
        -------
        RetrievalEngine
        """
        index = VectorIndex.load(index_directory)
        return cls(index=index, config=config)
