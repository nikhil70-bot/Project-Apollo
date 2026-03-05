"""
example_index.py
----------------
Demonstrates how to use the embedding and vector indexing pipeline.

This script:
  1. Ingests sample documents from sample_docs/ using the ingestion module.
  2. Embeds all DocumentChunks using the offline sentence-transformers model.
  3. Builds a VectorIndex from the embedded chunks.
  4. Persists the index to disk at index_store/.
  5. Loads the index back from disk.
  6. Embeds an example query string and searches for the top-k candidates.
  7. Prints each candidate with its similarity score and text excerpt.

Usage
-----
    python example_index.py

Note: On first run, sentence-transformers will download the model weights
(~22 MB for all-MiniLM-L6-v2) to the local HuggingFace cache.
All subsequent runs are fully offline.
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
from pharma_intelligence.ingestion import ingest_directory, ChunkConfig
from pharma_intelligence.indexing import (
    Embedder,
    EmbedderConfig,
    VectorIndex,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DOCUMENT_DIR = Path(__file__).parent / "sample_docs"
INDEX_DIR    = Path(__file__).parent / "index_store"

CHUNK_CONFIG = ChunkConfig(chunk_size=800, chunk_overlap=150)

EMBEDDER_CONFIG = EmbedderConfig(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    batch_size=32,
    normalize=True,       # ensures cosine similarity via inner product
)

EXAMPLE_QUERIES = [
    "What were the adverse events in the clinical trial?",
    "What is the regulatory submission timeline?",
    "What was the primary endpoint of the Phase 2 trial?",
]

TOP_K = 3  # candidates to retrieve per query


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("  PharmaIntelligence – Embedding & Indexing Demo")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1: Ingest documents → Documents + DocumentChunks
    # -----------------------------------------------------------------------
    print("\n[1] Ingesting documents from:", DOCUMENT_DIR)
    documents, chunks = ingest_directory(DOCUMENT_DIR, chunk_config=CHUNK_CONFIG)

    if not documents:
        print("No documents found.  Add files to sample_docs/ and re-run.")
        sys.exit(0)

    # Build a doc_id → Document map for later provenance resolution.
    doc_map = {doc.id: doc for doc in documents}

    print(f"    Ingested {len(documents)} document(s), {len(chunks)} chunk(s).")

    # -----------------------------------------------------------------------
    # Step 2: Embed all chunks
    # -----------------------------------------------------------------------
    print("\n[2] Generating embeddings…")
    embedder = Embedder(config=EMBEDDER_CONFIG)
    indexed_chunks = embedder.embed_chunks(chunks, doc_map)
    print(f"    Produced {len(indexed_chunks)} IndexedChunk(s).")
    print(f"    Embedding dimension: {embedder.embedding_dim}")

    # -----------------------------------------------------------------------
    # Step 3: Build the vector index
    # -----------------------------------------------------------------------
    print("\n[3] Building vector index…")
    index = VectorIndex(embedding_dim=embedder.embedding_dim)
    index.build(indexed_chunks, doc_map)
    print(f"    Index contains {index.total_entries} active entries.")

    # -----------------------------------------------------------------------
    # Step 4: Persist the index to disk
    # -----------------------------------------------------------------------
    print(f"\n[4] Saving index to: {INDEX_DIR}")
    index.save(INDEX_DIR)

    # -----------------------------------------------------------------------
    # Step 5: Reload the index from disk (verify persistence)
    # -----------------------------------------------------------------------
    print("\n[5] Loading index from disk…")
    loaded_index = VectorIndex.load(INDEX_DIR)
    print(f"    Loaded index has {loaded_index.total_entries} active entries.")

    # -----------------------------------------------------------------------
    # Step 6: Search using example queries
    # -----------------------------------------------------------------------
    print("\n[6] Running example queries against the loaded index…")
    print("-" * 70)

    for query_text in EXAMPLE_QUERIES:
        print(f"\n  Query: \"{query_text}\"")

        # Embed the query using the same model.
        query_vector = embedder.embed_text(query_text)

        # Retrieve candidates (no ranking logic yet – ordered by raw cosine score).
        candidates = loaded_index.search_by_vector(query_vector, top_k=TOP_K)

        if not candidates:
            print("  No candidates found.")
            continue

        for candidate in candidates:
            entry = candidate.entry
            preview = entry.text[:120].replace("\n", " ").strip()
            print(
                f"\n    Rank #{candidate.rank}  score={candidate.score:.4f}\n"
                f"    Document : {entry.document_filename}\n"
                f"    Chunk    : #{entry.chunk_index}  "
                f"(chars {entry.start_position}–{entry.end_position})\n"
                f"    Preview  : {preview}…"
            )

    print("\n" + "-" * 70)
    print("Done.")


if __name__ == "__main__":
    main()
