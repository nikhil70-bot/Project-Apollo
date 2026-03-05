"""
test_reasoning.py
-----------------
Unit tests for the reasoning layer: prompt construction, model output
parsing, source reference deduplication, and answer assembly.

No LLM or vector index is required – all heavy I/O is either avoided or
mocked.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pharma_intelligence.reasoning.engine import ReasoningEngine, ReasoningConfig
from pharma_intelligence.reasoning.models import AnswerResponse, EvidenceItem, SourceReference
from pharma_intelligence.reasoning.prompt import PromptBuilder, _format_evidence_block
from pharma_intelligence.retrieval.models import RetrievalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_result(
    rank: int = 1,
    score: float = 0.8,
    doc_id: str = "doc-1",
    doc_filename: str = "report.txt",
    chunk_index: int = 0,
    start: int = 0,
    end: int = 100,
    text: str = "Sample evidence text.",
) -> RetrievalResult:
    vec = np.zeros(8, dtype=np.float32)
    return RetrievalResult(
        rank=rank,
        score=score,
        chunk_id=f"chunk-{rank}",
        document_id=doc_id,
        document_filename=doc_filename,
        chunk_index=chunk_index,
        start_position=start,
        end_position=end,
        text=text,
    )


def _make_engine() -> ReasoningEngine:
    """Return a ReasoningEngine with all I/O replaced by mocks."""
    mock_retrieval_engine = MagicMock()
    engine = ReasoningEngine(
        retrieval_engine=mock_retrieval_engine,
        config=ReasoningConfig(),
    )
    # Replace the LLM client so no Ollama server is needed.
    engine._llm = MagicMock()
    return engine


# ---------------------------------------------------------------------------
# PromptBuilder
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    def test_system_prompt_is_non_empty(self):
        sp = PromptBuilder.build_system_prompt()
        assert len(sp) > 100

    def test_system_prompt_mentions_json(self):
        sp = PromptBuilder.build_system_prompt()
        assert "JSON" in sp

    def test_user_prompt_contains_query(self):
        builder = PromptBuilder()
        results = [_make_result()]
        prompt = builder.build_user_prompt("What is the primary endpoint?", results)
        assert "What is the primary endpoint?" in prompt

    def test_user_prompt_contains_evidence_label(self):
        builder = PromptBuilder()
        results = [_make_result(rank=1, text="Evidence chunk one.")]
        prompt = builder.build_user_prompt("query", results)
        assert "[E1]" in prompt

    def test_build_messages_returns_two_messages(self):
        builder = PromptBuilder()
        messages = builder.build_messages("query?", [_make_result()])
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_format_evidence_block_empty_returns_no_evidence(self):
        result = _format_evidence_block([])
        assert "No evidence retrieved" in result

    def test_format_evidence_block_labels_evidence(self):
        results = [
            _make_result(rank=1, text="First chunk."),
            _make_result(rank=2, text="Second chunk."),
        ]
        block = _format_evidence_block(results)
        assert "[E1]" in block
        assert "[E2]" in block
        assert "First chunk." in block
        assert "Second chunk." in block

    def test_format_evidence_block_includes_score(self):
        results = [_make_result(score=0.7654)]
        block = _format_evidence_block(results)
        assert "0.7654" in block


# ---------------------------------------------------------------------------
# _parse_model_output
# ---------------------------------------------------------------------------

class TestParseModelOutput:
    def _parse(self, raw: str):
        engine = _make_engine()
        return engine._parse_model_output(raw_output=raw, query="test query")

    def test_valid_json_parses_correctly(self):
        payload = json.dumps({
            "answer_summary": "The trial met its primary endpoint.",
            "key_findings": ["Finding 1.", "Finding 2."],
        })
        summary, findings = self._parse(payload)
        assert summary == "The trial met its primary endpoint."
        assert findings == ["Finding 1.", "Finding 2."]

    def test_json_embedded_in_text_is_extracted(self):
        preamble = "Sure, here is my analysis:\n"
        payload = json.dumps({
            "answer_summary": "Embedded answer.",
            "key_findings": ["One."],
        })
        postamble = "\nThat is all."
        summary, findings = self._parse(preamble + payload + postamble)
        assert summary == "Embedded answer."
        assert findings == ["One."]

    def test_no_json_falls_back_to_raw_text(self):
        raw = "No JSON here – just plain text answer."
        summary, findings = self._parse(raw)
        assert summary == raw
        assert findings == []

    def test_malformed_json_falls_back(self):
        summary, findings = self._parse("{not valid json}")
        # Should fall back to raw text as summary.
        assert "{not valid json}" in summary

    def test_missing_answer_summary_key_returns_empty_string(self):
        payload = json.dumps({"key_findings": ["A."]})
        summary, findings = self._parse(payload)
        assert summary == ""
        assert findings == ["A."]

    def test_string_findings_wrapped_in_list(self):
        payload = json.dumps({
            "answer_summary": "OK",
            "key_findings": "Single string finding",
        })
        summary, findings = self._parse(payload)
        assert isinstance(findings, list)
        assert len(findings) == 1

    def test_empty_findings_list(self):
        payload = json.dumps({"answer_summary": "Summary.", "key_findings": []})
        summary, findings = self._parse(payload)
        assert findings == []


# ---------------------------------------------------------------------------
# _build_source_references
# ---------------------------------------------------------------------------

class TestBuildSourceReferences:
    def test_deduplicates_by_document_id(self):
        results = [
            _make_result(rank=1, doc_id="doc-1", doc_filename="a.txt"),
            _make_result(rank=2, doc_id="doc-1", doc_filename="a.txt"),
            _make_result(rank=3, doc_id="doc-2", doc_filename="b.txt"),
        ]
        sources = ReasoningEngine._build_source_references(results)
        assert len(sources) == 2

    def test_chunk_count_is_correct(self):
        results = [
            _make_result(rank=1, doc_id="doc-1", doc_filename="a.txt"),
            _make_result(rank=2, doc_id="doc-1", doc_filename="a.txt"),
            _make_result(rank=3, doc_id="doc-1", doc_filename="a.txt"),
        ]
        sources = ReasoningEngine._build_source_references(results)
        assert sources[0].chunk_count == 3

    def test_order_follows_first_appearance(self):
        results = [
            _make_result(rank=1, doc_id="doc-2", doc_filename="b.txt"),
            _make_result(rank=2, doc_id="doc-1", doc_filename="a.txt"),
        ]
        sources = ReasoningEngine._build_source_references(results)
        assert sources[0].document_filename == "b.txt"
        assert sources[1].document_filename == "a.txt"

    def test_single_result(self):
        results = [_make_result(rank=1, doc_id="doc-1", doc_filename="only.txt")]
        sources = ReasoningEngine._build_source_references(results)
        assert len(sources) == 1
        assert sources[0].chunk_count == 1


# ---------------------------------------------------------------------------
# _empty_response
# ---------------------------------------------------------------------------

class TestEmptyResponse:
    def test_empty_response_structure(self):
        engine = _make_engine()
        resp = engine._empty_response(query="test?", reason="Nothing found.")
        assert isinstance(resp, AnswerResponse)
        assert resp.query == "test?"
        assert resp.answer_summary == "Nothing found."
        assert resp.key_findings == []
        assert resp.supporting_sources == []
        assert resp.supporting_evidence == []
        assert resp.retrieval_count == 0


# ---------------------------------------------------------------------------
# ReasoningEngine.answer  (integration stub – no real LLM/index calls)
# ---------------------------------------------------------------------------

class TestReasoningEngineAnswer:
    def test_answer_returns_empty_response_when_no_evidence(self):
        engine = _make_engine()
        # Retrieval returns empty → should get graceful empty response.
        engine.retrieval_engine.retrieve.return_value = []
        resp = engine.answer("What is the dose?")
        assert isinstance(resp, AnswerResponse)
        assert resp.retrieval_count == 0

    def test_answer_returns_answer_response_with_evidence(self):
        engine = _make_engine()
        results = [_make_result(rank=1, text="XR-471 dose is 10 mg.")]
        engine.retrieval_engine.retrieve.return_value = results

        # LLM returns structured JSON.
        engine._llm.chat.return_value = json.dumps({
            "answer_summary": "The dose is 10 mg [E1].",
            "key_findings": ["Dose is 10 mg per [E1]."],
        })

        resp = engine.answer("What is the dose?")

        assert isinstance(resp, AnswerResponse)
        assert resp.answer_summary == "The dose is 10 mg [E1]."
        assert len(resp.key_findings) == 1
        assert len(resp.supporting_evidence) == 1
        assert len(resp.supporting_sources) == 1
        assert resp.retrieval_count == 1
