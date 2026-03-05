"""
example_answer.py
-----------------
Demonstrates the full RAG pipeline end-to-end:
  Retrieval → Prompt Construction → Local LLM Inference → Structured Answer

Prerequisites
-------------
1. Build and save the vector index:
       python example_index.py

2. Install and start the Ollama server:
       # Install from https://ollama.com  (one-time setup)
       ollama serve                         # start the local server
       ollama pull llama3.2                 # download the model (~2 GB)

3. Run this script:
       python example_answer.py

The script also includes an offline fallback mode that demonstrates the
full pipeline structure when Ollama is not available, using a stub LLM
response.  This allows you to inspect the prompt construction, evidence
assembly, and output parsing without a running model.
"""

import json
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from pharma_intelligence.reasoning import (
    ReasoningEngine,
    ReasoningConfig,
    LLMConfig,
    AnswerResponse,
)
from pharma_intelligence.indexing import EmbedderConfig

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INDEX_DIR = Path(__file__).parent / "index_store"

REASONING_CONFIG = ReasoningConfig(
    default_k=4,
    min_score_threshold=0.10,
    llm_config=LLMConfig(
        model_name="mistral",       # change to any locally available Ollama model
        temperature=0.1,            # low temperature for factual research tasks
        max_tokens=1024,
    ),
    embedder_config=EmbedderConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        normalize=True,
    ),
)

EXAMPLE_QUERIES = [
    "What adverse events occurred in the clinical trial?",
    "What is the regulatory submission timeline for EU and US approval?",
    "What were the pharmacokinetics and dosing findings?",
]


# ---------------------------------------------------------------------------
# Answer display helper
# ---------------------------------------------------------------------------

def print_answer(response: AnswerResponse) -> None:
    """Pretty-print a structured AnswerResponse."""
    hr = "=" * 70

    print(f"\n{hr}")
    print(f"  QUERY: {response.query}")
    print(hr)

    print(f"\n  ANSWER SUMMARY")
    print(f"  {'–' * 66}")
    # Wrap summary at 66 chars for readability
    words = response.answer_summary.split()
    line, lines = [], []
    for word in words:
        if sum(len(w) + 1 for w in line) + len(word) > 66:
            lines.append("  " + " ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append("  " + " ".join(line))
    print("\n".join(lines))

    if response.key_findings:
        print(f"\n  KEY FINDINGS")
        print(f"  {'–' * 66}")
        for i, finding in enumerate(response.key_findings, start=1):
            print(f"  {i}. {finding}")

    if response.supporting_sources:
        print(f"\n  SOURCES")
        print(f"  {'–' * 66}")
        for src in response.supporting_sources:
            print(f"  • {src.document_filename}  ({src.chunk_count} chunk(s) cited)")

    if response.supporting_evidence:
        print(f"\n  EVIDENCE USED  (retrieved before answer generation)")
        print(f"  {'–' * 66}")
        for ev in response.supporting_evidence:
            preview = ev.excerpt[:200].replace("\n", " ").strip()
            if len(ev.excerpt) > 200:
                preview += "…"
            print(
                f"  [E{response.supporting_evidence.index(ev) + 1}] "
                f"{ev.document_filename}  "
                f"chunk #{ev.chunk_index}  "
                f"pos [{ev.start_position}:{ev.end_position}]  "
                f"score={ev.relevance_score:.4f}"
            )
            print(f"      {preview}")
            print()

    print(f"  Model    : {response.model_name}")
    print(f"  Evidence : {response.retrieval_count} chunk(s) retrieved")
    print(f"  Generated: {response.generated_at.strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(hr)


# ---------------------------------------------------------------------------
# Stub LLM fallback (used when Ollama is not running)
# ---------------------------------------------------------------------------

def _run_with_stub(engine: ReasoningEngine, query: str) -> AnswerResponse:
    """
    Demonstrate the pipeline using a stub LLM response.

    This shows prompt construction and evidence assembly without requiring
    a running Ollama server.  The stub returns a valid JSON structure that
    the engine's parser will process normally.
    """
    from pharma_intelligence.reasoning.prompt import PromptBuilder
    from pharma_intelligence.reasoning.models import AnswerResponse, EvidenceItem, SourceReference
    from datetime import datetime

    results = engine.retrieve_evidence(query, k=REASONING_CONFIG.default_k)

    if not results:
        print("  [STUB] No evidence retrieved for this query.")
        return engine._empty_response(query, "No relevant evidence found.")

    # Show the prompt that would be sent to the model
    builder = PromptBuilder()
    messages = builder.build_messages(query, results)
    print("\n  [STUB] System prompt (first 400 chars):")
    print("  " + messages[0]["content"][:400].replace("\n", "\n  "))
    print("\n  [STUB] User prompt (first 600 chars):")
    print("  " + messages[1]["content"][:600].replace("\n", "\n  "))

    # Synthesise a stub JSON answer from the evidence
    stub_summary = (
        f"[STUB RESPONSE – Ollama not running] "
        f"Based on {len(results)} retrieved evidence chunk(s), "
        f"this query relates to: {', '.join(set(r.document_filename for r in results))}. "
        f"The top result (score={results[0].score:.4f}) was from "
        f"'{results[0].document_filename}' at chunk #{results[0].chunk_index}."
    )
    stub_findings = [
        f"[E{i+1}] Evidence from '{r.document_filename}' (score={r.score:.4f}): "
        + r.text[:120].replace("\n", " ").strip() + "…"
        for i, r in enumerate(results)
    ]

    evidence_items = [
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

    seen: dict = {}
    for r in results:
        if r.document_id not in seen:
            seen[r.document_id] = SourceReference(r.document_id, r.document_filename, 1)
        else:
            seen[r.document_id].chunk_count += 1

    return AnswerResponse(
        query=query,
        answer_summary=stub_summary,
        key_findings=stub_findings,
        supporting_sources=list(seen.values()),
        supporting_evidence=evidence_items,
        model_name="[STUB – no model called]",
        retrieval_count=len(results),
        raw_model_output="[stub – no LLM output]",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("  PharmaIntelligence – Answer Generation Demo  (RAG)")
    print("=" * 70)

    # Check index
    if not INDEX_DIR.exists():
        print(
            "\nERROR: Index not found at '{}'.".format(INDEX_DIR),
            "\nRun 'python example_index.py' first."
        )
        sys.exit(1)

    print(f"\n[1] Loading retrieval engine from: {INDEX_DIR}")
    engine = ReasoningEngine.from_index_directory(
        index_directory=INDEX_DIR,
        config=REASONING_CONFIG,
    )
    print(f"    Index loaded – {engine.retrieval_engine.index.total_entries} entries.")

    # Detect whether Ollama is available
    ollama_ready = engine._llm.is_available()

    if ollama_ready:
        print(f"\n[2] Ollama server detected – model '{REASONING_CONFIG.llm_config.model_name}' is available.")
        print("    Running live RAG queries…\n")
    else:
        print(
            f"\n[2] Ollama server not detected or model "
            f"'{REASONING_CONFIG.llm_config.model_name}' not pulled."
        )
        print(
            "    Running in STUB mode to demonstrate pipeline structure.\n"
            "    To run with a real model:\n"
            "      1. Install Ollama: https://ollama.com\n"
            "      2. ollama serve\n"
            f"      3. ollama pull mistral    (or gemma3:4b, llama3.2, phi3, etc.)\n"
        )

    # Run queries
    for query in EXAMPLE_QUERIES:
        if ollama_ready:
            response = engine.answer(query)
        else:
            response = _run_with_stub(engine, query)

        print_answer(response)

    # Demonstrate to_dict() / JSON serialisation
    print("\n[3] JSON serialisation demo (last response):")
    last_response = (
        engine.answer(EXAMPLE_QUERIES[0])
        if ollama_ready
        else _run_with_stub(engine, EXAMPLE_QUERIES[0])
    )
    serialised = json.dumps(last_response.to_dict(), indent=2)
    print(serialised[:800] + "\n  …[truncated]" if len(serialised) > 800 else serialised)

    print("\nDone.")


if __name__ == "__main__":
    main()
