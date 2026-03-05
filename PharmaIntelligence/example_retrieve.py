"""
example_retrieve.py
-------------------
Demonstrates the retrieval engine end-to-end.

This script assumes that the vector index has already been built and saved
to ``index_store/`` by running ``example_index.py`` first.

What this script does
---------------------
1. Loads the persisted VectorIndex from disk.
2. Constructs a RetrievalEngine around the index.
3. Runs several example natural language queries.
4. Prints the ranked RetrievalResult list for each query.

Usage
-----
    # Build the index first (if not already done):
    python example_index.py

    # Then run retrieval:
    python example_retrieve.py

No language model is called.  No answers are generated.
This stage focuses exclusively on evidence retrieval.
"""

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
from pharma_intelligence.retrieval import RetrievalEngine, RetrievalConfig
from pharma_intelligence.indexing import EmbedderConfig

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INDEX_DIR = Path(__file__).parent / "index_store"

# Retrieval settings
RETRIEVAL_CONFIG = RetrievalConfig(
    default_top_k=3,
    min_score_threshold=0.10,       # drop anything below 10% cosine similarity
    embedder_config=EmbedderConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        normalize=True,
    ),
)

# Example queries that a pharma analyst might ask
EXAMPLE_QUERIES = [
    "What adverse events occurred during the clinical trial?",
    "What is the regulatory submission timeline for the EU and US?",
    "What was the primary endpoint and was it met?",
    "What are the pharmacokinetics of XR-471?",
    "What are the risks that could delay the submission?",
]

TOP_K = 3


# ---------------------------------------------------------------------------
# Helper: print a single result block
# ---------------------------------------------------------------------------

def print_result(result) -> None:
    separator = "  " + "-" * 66
    print(f"\n  Rank #{result.rank}  |  score={result.score:.4f}")
    print(f"  Document : {result.document_filename}")
    print(f"  Chunk    : #{result.chunk_index}  "
          f"(chars {result.start_position}–{result.end_position})")
    print(f"  Chunk ID : {result.chunk_id}")
    # Show the first 300 characters of text with clean formatting.
    text_preview = result.text[:300].replace("\n", " ").strip()
    if len(result.text) > 300:
        text_preview += "…"
    print(f"  Excerpt  : {text_preview}")
    print(separator)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("  PharmaIntelligence – Retrieval Engine Demo")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1: Check the index exists
    # -----------------------------------------------------------------------
    if not INDEX_DIR.exists():
        print(
            f"\nERROR: Index not found at '{INDEX_DIR}'.\n"
            "Run 'python example_index.py' first to build and save the index."
        )
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Step 2: Load the index and construct the engine
    # -----------------------------------------------------------------------
    print(f"\n[1] Loading index from: {INDEX_DIR}")
    engine = RetrievalEngine.from_index_directory(
        index_directory=INDEX_DIR,
        config=RETRIEVAL_CONFIG,
    )
    print(f"    Index loaded – {engine.index.total_entries} active entries.")
    print(f"    Score threshold : {RETRIEVAL_CONFIG.min_score_threshold}")
    print(f"    Default top-k   : {RETRIEVAL_CONFIG.default_top_k}")

    # -----------------------------------------------------------------------
    # Step 3: Run example queries
    # -----------------------------------------------------------------------
    print(f"\n[2] Running {len(EXAMPLE_QUERIES)} example queries (top-k={TOP_K})…")

    for query_text in EXAMPLE_QUERIES:
        print("\n" + "=" * 70)
        print(f"  QUERY: \"{query_text}\"")
        print("=" * 70)

        results = engine.retrieve(query_text, k=TOP_K)

        if not results:
            print("  No results returned (index may be empty or threshold too high).")
            continue

        print(f"  Returned {len(results)} result(s):\n")
        for result in results:
            print_result(result)

    # -----------------------------------------------------------------------
    # Step 4: Demonstrate lower-level API (make_query + search separately)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  LOWER-LEVEL API DEMO: make_query() → search()")
    print("=" * 70)

    raw_query = "serious adverse events and safety outcomes"
    print(f"\n  Query text : \"{raw_query}\"")

    # Embed the query separately – useful for caching or batch embedding.
    retrieval_query = engine.make_query(raw_query)
    print(f"  Embedding  : shape={retrieval_query.embedding.shape}, "
          f"dtype={retrieval_query.embedding.dtype}")
    print(f"  Model      : {retrieval_query.model_name}")

    # Pass the pre-embedded query to the search step.
    results = engine.search(retrieval_query, k=2)
    print(f"\n  Top-2 results:")
    for result in results:
        print_result(result)

    print("\nDone.")


if __name__ == "__main__":
    main()
