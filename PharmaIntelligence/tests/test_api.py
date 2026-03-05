"""
test_api.py
-----------
Unit tests for the FastAPI REST endpoints.

The ReasoningEngine is fully mocked so no index, embedder, or LLM is
required.  TestClient is used to exercise the real routing, validation,
and schema serialisation layers.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from pharma_intelligence.api.app import create_app
from pharma_intelligence.reasoning.models import (
    AnswerResponse,
    EvidenceItem,
    SourceReference,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_mock_engine(docs_dir: Path) -> MagicMock:
    """Build a MagicMock that satisfies all calls app.py makes on the engine."""
    engine = MagicMock()

    # Index stats
    engine.retrieval_engine.index.total_entries = 4
    engine.retrieval_engine.index.all_entries = []

    # LLM health
    engine._llm.is_available.return_value = True

    # Default answer() return value
    engine.answer.return_value = AnswerResponse(
        query="test query",
        answer_summary="Summary of findings.",
        key_findings=["Finding one.", "Finding two."],
        supporting_sources=[
            SourceReference(
                document_id="doc-1",
                document_filename="sample.txt",
                chunk_count=2,
            )
        ],
        supporting_evidence=[
            EvidenceItem(
                chunk_id="chunk-1",
                document_id="doc-1",
                document_filename="sample.txt",
                chunk_index=0,
                start_position=0,
                end_position=100,
                relevance_score=0.85,
                excerpt="Relevant passage from the document.",
            )
        ],
        model_name="test-model",
        retrieval_count=1,
        generated_at=datetime.now(timezone.utc),
        raw_model_output="{}",
    )

    return engine


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "sample.txt").write_text("Sample document content for testing.", encoding="utf-8")
    return d


@pytest.fixture
def client(docs_dir: Path, tmp_path: Path):
    """TestClient with mocked ReasoningEngine – no real index needed."""
    mock_engine = _make_mock_engine(docs_dir)
    with patch(
        "pharma_intelligence.api.app.ReasoningEngine.from_index_directory",
        return_value=mock_engine,
    ):
        app = create_app(
            index_directory=tmp_path / "index_store",
            documents_directory=docs_dir,
            model_name="test-model",
        )
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client: TestClient):
        data = client.get("/health").json()
        assert "status" in data
        assert "model_name" in data
        assert "index_size" in data
        assert "ollama_available" in data

    def test_health_status_is_ok(self, client: TestClient):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_health_shows_index_size(self, client: TestClient):
        data = client.get("/health").json()
        assert data["index_size"] == 4  # set in mock_engine


# ---------------------------------------------------------------------------
# GET /documents
# ---------------------------------------------------------------------------

class TestDocumentsEndpoint:
    def test_documents_returns_200(self, client: TestClient):
        response = client.get("/documents")
        assert response.status_code == 200

    def test_documents_response_structure(self, client: TestClient):
        data = client.get("/documents").json()
        assert "documents" in data
        assert "total" in data
        assert isinstance(data["documents"], list)

    def test_documents_total_matches_list_length(self, client: TestClient):
        data = client.get("/documents").json()
        assert data["total"] == len(data["documents"])


# ---------------------------------------------------------------------------
# GET /document
# ---------------------------------------------------------------------------

class TestDocumentEndpoint:
    def test_existing_document_returns_200(self, client: TestClient):
        response = client.get("/document", params={"filename": "sample.txt"})
        assert response.status_code == 200

    def test_existing_document_content(self, client: TestClient):
        data = client.get("/document", params={"filename": "sample.txt"}).json()
        assert data["filename"] == "sample.txt"
        assert "content" in data
        assert "character_count" in data
        assert data["character_count"] == len(data["content"])

    def test_missing_document_returns_404(self, client: TestClient):
        response = client.get("/document", params={"filename": "nonexistent.txt"})
        assert response.status_code == 404

    def test_path_traversal_returns_400(self, client: TestClient):
        response = client.get("/document", params={"filename": "../etc/passwd"})
        assert response.status_code == 400

    def test_no_filename_param_returns_422(self, client: TestClient):
        response = client.get("/document")
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /ask
# ---------------------------------------------------------------------------

class TestAskEndpoint:
    def test_ask_returns_200(self, client: TestClient):
        response = client.get("/ask", params={"query": "What is the dose?"})
        assert response.status_code == 200

    def test_ask_response_structure(self, client: TestClient):
        data = client.get("/ask", params={"query": "What is the dose?"}).json()
        assert "query" in data
        assert "answer_summary" in data
        assert "key_findings" in data
        assert "supporting_sources" in data
        assert "supporting_evidence" in data
        assert "model_name" in data
        assert "retrieval_count" in data
        assert "generated_at" in data

    def test_ask_short_query_rejected(self, client: TestClient):
        # min_length=3 enforced by the Query() parameter.
        response = client.get("/ask", params={"query": "hi"})
        assert response.status_code == 422

    def test_ask_missing_query_rejected(self, client: TestClient):
        response = client.get("/ask")
        assert response.status_code == 422

    def test_ask_k_out_of_range_rejected(self, client: TestClient):
        # k must be ge=1, le=20.
        response = client.get("/ask", params={"query": "test query", "k": 99})
        assert response.status_code == 422

    def test_ask_propagates_model_output(self, client: TestClient):
        data = client.get("/ask", params={"query": "What is the dose?"}).json()
        assert data["answer_summary"] == "Summary of findings."
        assert data["key_findings"] == ["Finding one.", "Finding two."]
        assert data["model_name"] == "test-model"

    def test_ask_evidence_items_have_required_fields(self, client: TestClient):
        data = client.get("/ask", params={"query": "adverse events?"}).json()
        for ev in data["supporting_evidence"]:
            assert "chunk_id" in ev
            assert "document_filename" in ev
            assert "excerpt" in ev
            assert "relevance_score" in ev


# ---------------------------------------------------------------------------
# GET /  (redirect)
# ---------------------------------------------------------------------------

class TestRootRedirect:
    def test_root_redirects_to_ui(self, client: TestClient):
        # Follow the redirect.
        response = client.get("/", follow_redirects=False)
        assert response.status_code in (301, 302, 307, 308)
        assert "/ui/" in response.headers.get("location", "")
