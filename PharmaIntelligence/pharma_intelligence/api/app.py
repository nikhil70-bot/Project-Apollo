"""
app.py
------
FastAPI application for the PharmaIntelligence research platform.

Endpoints
---------
GET  /health                 Status, model name, index size.
GET  /ask?query=&k=          Run a full RAG query; returns AnswerResponse.
GET  /documents              List all indexed documents.
GET  /document?filename=     Return the full text of a document.

The app is instantiated via the ``create_app`` factory so that tests
and the run_server entry-point can both import it without side effects.

Static files
------------
The ui/ directory is mounted at /ui and the root redirects there.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from pharma_intelligence.reasoning.engine import ReasoningEngine, ReasoningConfig
from pharma_intelligence.reasoning.llm import LLMConfig

from .schemas import (
    AnswerResponseSchema,
    DocumentContentSchema,
    DocumentListSchema,
    DocumentSummarySchema,
    EvidenceItemSchema,
    HealthSchema,
    SourceReferenceSchema,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default paths (resolved relative to the project root)
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent.parent
_DEFAULT_INDEX_DIR = _PROJECT_ROOT / "index_store"
_DEFAULT_DOCS_DIR = _PROJECT_ROOT / "sample_docs"
_UI_DIR = _PROJECT_ROOT / "ui"


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_app(
    index_directory: Path | None = None,
    documents_directory: Path | None = None,
    model_name: str = "mistral",
) -> FastAPI:
    """
    Build and return the FastAPI application.

    Parameters
    ----------
    index_directory     : Path to the persisted VectorIndex (index_store/).
    documents_directory : Directory containing the original source documents.
    model_name          : Ollama model name to use for answer generation.
    """
    index_dir = Path(index_directory or _DEFAULT_INDEX_DIR)
    docs_dir = Path(documents_directory or _DEFAULT_DOCS_DIR)

    # ------------------------------------------------------------------
    # Engine config – declared before the app so the lifespan closure can
    # capture it without circular references.
    # ------------------------------------------------------------------

    reasoning_config = ReasoningConfig(
        default_k=5,
        min_score_threshold=0.10,
        llm_config=LLMConfig(model_name=model_name),
    )

    engine: ReasoningEngine | None = None

    # ------------------------------------------------------------------
    # Lifespan – replaces the deprecated @app.on_event("startup") pattern
    # (FastAPI >= 0.93 recommends the lifespan context manager approach).
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def _lifespan(application: FastAPI):
        nonlocal engine
        try:
            engine = ReasoningEngine.from_index_directory(
                index_directory=index_dir,
                config=reasoning_config,
            )
            logger.info("ReasoningEngine loaded from '%s'.", index_dir)
        except Exception as exc:  # pragma: no cover
            logger.error("Failed to load engine: %s", exc)
            raise
        yield  # application runs; shutdown code (if any) goes after yield

    # ------------------------------------------------------------------
    # Create FastAPI instance
    # ------------------------------------------------------------------

    app = FastAPI(
        title="PharmaIntelligence Research API",
        description=(
            "Offline document intelligence platform. "
            "Query internal documents with evidence-backed AI answers."
        ),
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=_lifespan,
    )

    # ------------------------------------------------------------------
    # CORS – restrict to localhost origins; no cross-origin requests needed
    # for local operation.
    # ------------------------------------------------------------------

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:8000",
            "http://localhost:8000",
        ],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Helper: access the active index entries
    # ------------------------------------------------------------------

    def _indexed_documents() -> list[DocumentSummarySchema]:
        """
        Aggregate VectorIndexEntry records into per-document summaries.

        Uses the public ``all_entries`` property to avoid accessing private
        internal state of VectorIndex directly.
        """
        if engine is None:  # pragma: no cover
            return []

        seen: dict[str, DocumentSummarySchema] = {}

        for entry in engine.retrieval_engine.index.all_entries:
            fn = entry.document_filename
            if fn not in seen:
                seen[fn] = DocumentSummarySchema(
                    document_id=entry.document_id,
                    filename=fn,
                    chunk_count=0,
                )
            seen[fn].chunk_count += 1

        return list(seen.values())

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def _root() -> RedirectResponse:
        return RedirectResponse(url="/ui/index.html")

    # ---- /health -------------------------------------------------------

    @app.get("/health", response_model=HealthSchema, tags=["System"])
    def health() -> HealthSchema:
        """Return API status, model, and index information."""
        index_size = 0
        if engine is not None:
            # Use the public total_entries property rather than private fields.
            index_size = engine.retrieval_engine.index.total_entries

        ollama_ok = False
        if engine is not None:
            try:
                ollama_ok = engine._llm.is_available()
            except Exception:  # pragma: no cover
                pass

        return HealthSchema(
            status="ok",
            model_name=reasoning_config.llm_config.model_name,
            index_size=index_size,
            documents_directory=str(docs_dir),
            ollama_available=ollama_ok,
        )

    # ---- /ask ----------------------------------------------------------

    @app.get("/ask", response_model=AnswerResponseSchema, tags=["Research"])
    def ask(
        query: str = Query(..., min_length=3, description="Natural language question"),
        k: int = Query(default=5, ge=1, le=20, description="Number of evidence chunks to retrieve"),
    ) -> AnswerResponseSchema:
        """
        Run a complete RAG query and return a structured answer with evidence.

        The response includes:
        - ``answer_summary``: The LLM-generated answer grounded in documents.
        - ``key_findings``:   Bulleted findings with evidence labels.
        - ``supporting_sources``: Deduplicated list of source documents.
        - ``supporting_evidence``: Retrieved chunks with scores and excerpts.
        """
        if engine is None:  # pragma: no cover
            raise HTTPException(status_code=503, detail="Engine not ready.")

        try:
            response = engine.answer(query=query, k=k)
        except Exception as exc:
            logger.exception("Error during answer generation: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=f"Answer generation failed: {exc}",
            ) from exc

        return AnswerResponseSchema(
            query=response.query,
            answer_summary=response.answer_summary,
            key_findings=response.key_findings,
            supporting_sources=[
                SourceReferenceSchema(
                    document_id=s.document_id,
                    document_filename=s.document_filename,
                    chunk_count=s.chunk_count,
                )
                for s in response.supporting_sources
            ],
            supporting_evidence=[
                EvidenceItemSchema(
                    chunk_id=e.chunk_id,
                    document_id=e.document_id,
                    document_filename=e.document_filename,
                    chunk_index=e.chunk_index,
                    start_position=e.start_position,
                    end_position=e.end_position,
                    relevance_score=e.relevance_score,
                    excerpt=e.excerpt,
                )
                for e in response.supporting_evidence
            ],
            model_name=response.model_name,
            retrieval_count=response.retrieval_count,
            generated_at=response.generated_at.isoformat()
            if hasattr(response.generated_at, "isoformat")
            else str(response.generated_at),
        )

    # ---- /documents ----------------------------------------------------

    @app.get("/documents", response_model=DocumentListSchema, tags=["Documents"])
    def documents() -> DocumentListSchema:
        """Return the list of all documents currently indexed."""
        docs = _indexed_documents()
        return DocumentListSchema(documents=docs, total=len(docs))

    # ---- /document -----------------------------------------------------

    @app.get("/document", response_model=DocumentContentSchema, tags=["Documents"])
    def document(
        filename: str = Query(..., description="Document filename to retrieve"),
    ) -> DocumentContentSchema:
        """
        Return the full text content of a document from the documents directory.

        The filename is matched against the files in ``documents_directory``.
        """
        target = docs_dir / filename

        # Safety: prevent path traversal
        try:
            target.resolve().relative_to(docs_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid filename.") from exc

        if not target.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Document '{filename}' not found in {docs_dir}.",
            )

        try:
            content = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not read file: {exc}",
            ) from exc

        return DocumentContentSchema(
            filename=filename,
            content=content,
            character_count=len(content),
        )

    # ------------------------------------------------------------------
    # Mount UI static files (must come last to avoid shadowing routes)
    # ------------------------------------------------------------------

    if _UI_DIR.exists():
        app.mount("/ui", StaticFiles(directory=str(_UI_DIR), html=True), name="ui")
        logger.info("UI static files mounted from '%s'.", _UI_DIR)
    else:
        logger.warning(
            "UI directory '%s' not found – UI will not be served.", _UI_DIR
        )

    return app
