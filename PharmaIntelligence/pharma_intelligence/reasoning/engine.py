"""
engine.py
---------
The reasoning engine: retrieval → prompt construction → LLM inference
→ structured answer parsing.

This module is the top-level orchestrator for answer generation.  It:

1. Accepts a natural language query and an optional k value.
2. Delegates to the RetrievalEngine for evidence retrieval.
3. Constructs a grounded prompt via PromptBuilder.
4. Calls the local LLM via LLMClient.
5. Parses the model's JSON output into an AnswerResponse.
6. Falls back gracefully if the model output is malformed.

Separation of concerns
-----------------------
The ReasoningEngine holds references to:
  - RetrievalEngine (from the retrieval layer)
  - LLMClient       (local model runtime)
  - PromptBuilder   (stateless prompt construction)

It produces AnswerResponse objects.
It knows nothing about ingestion, indexing, or the UI.

Public interface
----------------
``ReasoningConfig``
    Controls default k, min score threshold, and LLM parameters.

``ReasoningEngine``
    answer(query, k) → AnswerResponse
        The primary entry-point.  Full pipeline in one call.

    retrieve_evidence(query, k) → list[RetrievalResult]
        Expose the retrieval step in isolation (useful for debugging).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from pharma_intelligence.retrieval.engine import RetrievalEngine, RetrievalConfig
from pharma_intelligence.retrieval.models import RetrievalResult
from pharma_intelligence.indexing.embedder import EmbedderConfig
from pharma_intelligence.indexing.index import VectorIndex
from .llm import LLMClient, LLMConfig
from .models import AnswerResponse, EvidenceItem, SourceReference
from .prompt import PromptBuilder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ReasoningConfig
# ---------------------------------------------------------------------------

@dataclass
class ReasoningConfig:
    """
    Top-level configuration for the reasoning engine.

    Attributes
    ----------
    default_k           : Number of evidence chunks to retrieve per query.
    min_score_threshold : Minimum cosine similarity score for evidence
                          (passed through to RetrievalConfig).
    llm_config          : LLM model and inference parameters.
    embedder_config     : Must match the model used when the index was built.
    """

    default_k: int = 5
    min_score_threshold: float = 0.10
    llm_config: LLMConfig = field(default_factory=LLMConfig)
    embedder_config: EmbedderConfig = field(default_factory=EmbedderConfig)


# ---------------------------------------------------------------------------
# ReasoningEngine
# ---------------------------------------------------------------------------

class ReasoningEngine:
    """
    Orchestrates the full RAG pipeline: retrieve → prompt → generate → parse.

    Parameters
    ----------
    retrieval_engine : A built RetrievalEngine backed by a loaded VectorIndex.
    config           : ReasoningConfig.  Defaults to ReasoningConfig().
    """

    def __init__(
        self,
        retrieval_engine: RetrievalEngine,
        config: ReasoningConfig | None = None,
    ) -> None:
        self.retrieval_engine = retrieval_engine
        self.config = config or ReasoningConfig()
        self._llm = LLMClient(config=self.config.llm_config)
        self._prompt_builder = PromptBuilder()

    # ------------------------------------------------------------------
    # Primary entry-point
    # ------------------------------------------------------------------

    def answer(
        self,
        query: str,
        k: int | None = None,
    ) -> AnswerResponse:
        """
        Run the full RAG pipeline for a natural language query.

        Steps
        -----
        1. Retrieve top-k evidence chunks from the vector index.
        2. Build a grounded system + user prompt.
        3. Call the local LLM.
        4. Parse the model's JSON output.
        5. Return a fully populated AnswerResponse.

        Parameters
        ----------
        query : Natural language question from the user.
        k     : Number of evidence chunks to use.
                Defaults to config.default_k.

        Returns
        -------
        AnswerResponse
            Structured answer with summary, key findings, sources,
            and per-chunk evidence citations.
        """
        effective_k = k if k is not None else self.config.default_k

        logger.info("answer(%r, k=%d)", query[:60], effective_k)

        # --- Step 1: Retrieve evidence ------------------------------------
        results = self.retrieve_evidence(query, k=effective_k)

        if not results:
            logger.warning("No evidence retrieved for query: %r", query[:60])
            return self._empty_response(
                query=query,
                reason="No relevant evidence was found in the document index.",
            )

        # --- Step 2: Build prompt -----------------------------------------
        messages = self._prompt_builder.build_messages(query, results)

        log_prompt_size = sum(len(m["content"]) for m in messages)
        logger.debug("Prompt total length: %d characters", log_prompt_size)

        # --- Step 3: Call the LLM -----------------------------------------
        logger.info(
            "Sending prompt to model '%s' with %d evidence chunk(s)…",
            self.config.llm_config.model_name,
            len(results),
        )
        raw_output = self._llm.chat(messages)

        # --- Step 4: Parse the model output --------------------------------
        answer_summary, key_findings = self._parse_model_output(
            raw_output=raw_output,
            query=query,
        )

        # --- Step 5: Assemble EvidenceItems and SourceReferences -----------
        evidence_items = self._build_evidence_items(results)
        source_references = self._build_source_references(results)

        response = AnswerResponse(
            query=query,
            answer_summary=answer_summary,
            key_findings=key_findings,
            supporting_sources=source_references,
            supporting_evidence=evidence_items,
            model_name=self.config.llm_config.model_name,
            retrieval_count=len(results),
            raw_model_output=raw_output,
        )

        logger.info(
            "Answer generated: %d finding(s), %d source(s), %d evidence item(s).",
            len(key_findings),
            len(source_references),
            len(evidence_items),
        )

        return response

    # ------------------------------------------------------------------
    # Expose retrieval step in isolation
    # ------------------------------------------------------------------

    def retrieve_evidence(
        self,
        query: str,
        k: int | None = None,
    ) -> list[RetrievalResult]:
        """
        Only run the retrieval step, without generating an answer.

        Useful for inspecting evidence before calling the LLM.

        Parameters
        ----------
        query : Natural language query.
        k     : Number of chunks to retrieve.

        Returns
        -------
        list[RetrievalResult]
        """
        effective_k = k if k is not None else self.config.default_k
        return self.retrieval_engine.retrieve(query, k=effective_k)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_model_output(
        self,
        raw_output: str,
        query: str,
    ) -> tuple[str, list[str]]:
        """
        Parse the model's text output into (answer_summary, key_findings).

        The model is instructed to return a JSON object.  This method:
        1. Tries to parse the whole output as JSON.
        2. Falls back to extracting the first JSON object found in the text
           (handles models that add preamble text despite instructions).
        3. Falls back to treating the raw output as the summary if JSON
           parsing fails entirely.

        Returns
        -------
        tuple[str, list[str]]
            (answer_summary, key_findings)
        """
        # Attempt 1: direct parse.
        try:
            data = json.loads(raw_output)
            return self._extract_fields(data)
        except json.JSONDecodeError:
            pass

        # Attempt 2: find first {...} block in the output.
        json_match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                logger.debug("JSON extracted from model output via regex.")
                return self._extract_fields(data)
            except json.JSONDecodeError:
                pass

        # Attempt 3: graceful degradation — use raw text as summary.
        logger.warning(
            "Could not parse JSON from model output.  "
            "Using raw text as answer_summary."
        )
        return raw_output.strip(), []

    @staticmethod
    def _extract_fields(data: dict) -> tuple[str, list[str]]:
        """Extract answer_summary and key_findings from a parsed JSON dict."""
        summary = str(data.get("answer_summary", "")).strip()
        findings_raw = data.get("key_findings", [])

        if isinstance(findings_raw, list):
            findings = [str(f).strip() for f in findings_raw if f]
        else:
            findings = [str(findings_raw).strip()] if findings_raw else []

        return summary, findings

    # ------------------------------------------------------------------
    # Evidence assembly helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_evidence_items(results: list[RetrievalResult]) -> list[EvidenceItem]:
        """Map RetrievalResult objects to EvidenceItem output types."""
        return [
            EvidenceItem(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                document_filename=r.document_filename,
                chunk_index=r.chunk_index,
                start_position=r.start_position,
                end_position=r.end_position,
                relevance_score=r.score,
                excerpt=r.text,
            )
            for r in results
        ]

    @staticmethod
    def _build_source_references(
        results: list[RetrievalResult],
    ) -> list[SourceReference]:
        """
        Deduplicate results by document_id and build a SourceReference list.

        Documents are returned in order of first appearance (i.e. ordered
        by the rank of their highest-scoring chunk).
        """
        seen: dict[str, SourceReference] = {}
        for r in results:
            if r.document_id not in seen:
                seen[r.document_id] = SourceReference(
                    document_id=r.document_id,
                    document_filename=r.document_filename,
                    chunk_count=1,
                )
            else:
                seen[r.document_id].chunk_count += 1
        return list(seen.values())

    # ------------------------------------------------------------------
    # Empty / error response factory
    # ------------------------------------------------------------------

    def _empty_response(self, query: str, reason: str) -> AnswerResponse:
        """Return an AnswerResponse indicating no evidence was available."""
        return AnswerResponse(
            query=query,
            answer_summary=reason,
            key_findings=[],
            supporting_sources=[],
            supporting_evidence=[],
            model_name=self.config.llm_config.model_name,
            retrieval_count=0,
            raw_model_output="",
        )

    # ------------------------------------------------------------------
    # Factory: build engine directly from a persisted index
    # ------------------------------------------------------------------

    @classmethod
    def from_index_directory(
        cls,
        index_directory: str | Path,
        config: ReasoningConfig | None = None,
    ) -> "ReasoningEngine":
        """
        Convenience factory: load a VectorIndex from disk and return a
        ready-to-use ReasoningEngine in one call.

        Parameters
        ----------
        index_directory : Path written by VectorIndex.save().
        config          : Optional ReasoningConfig.

        Returns
        -------
        ReasoningEngine
        """
        resolved_config = config or ReasoningConfig()

        retrieval_config = RetrievalConfig(
            default_top_k=resolved_config.default_k,
            min_score_threshold=resolved_config.min_score_threshold,
            embedder_config=resolved_config.embedder_config,
        )

        retrieval_engine = RetrievalEngine.from_index_directory(
            index_directory=index_directory,
            config=retrieval_config,
        )

        return cls(retrieval_engine=retrieval_engine, config=resolved_config)
