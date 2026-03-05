"""
example_ingest.py
-----------------
Demonstrates how to use the document ingestion pipeline.

Usage
-----
Place documents (PDF, DOCX, TXT, MD) into the `sample_docs/` folder
(or point DOCUMENT_DIR at any directory you like), then run:

    python example_ingest.py

The script will:
  1. Ingest all supported documents from the specified directory.
  2. Print a summary of each ingested Document.
  3. Print the first chunk from each document to illustrate chunking output.
"""

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging setup – shows INFO-level pipeline messages in the console
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Import the ingestion public API
# ---------------------------------------------------------------------------
from pharma_intelligence.ingestion import ChunkConfig, ingest_directory

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Directory containing the documents to ingest.
# Change this path to point at your own document folder.
DOCUMENT_DIR = Path(__file__).parent / "sample_docs"

# Chunking parameters – override defaults here as needed.
CHUNK_CONFIG = ChunkConfig(
    chunk_size=800,    # characters per chunk
    chunk_overlap=150, # characters of overlap between adjacent chunks
)


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------

def main() -> None:
    # Ensure the sample directory exists; create an empty one as a placeholder
    # if it does not so the script does not crash on a fresh checkout.
    if not DOCUMENT_DIR.exists():
        DOCUMENT_DIR.mkdir(parents=True)
        print(f"Created empty sample directory: {DOCUMENT_DIR}")
        print("Add PDF, DOCX, TXT, or MD files to that folder and re-run.\n")

    print("=" * 70)
    print("  PharmaIntelligence – Document Ingestion Demo")
    print("=" * 70)
    print(f"  Source directory : {DOCUMENT_DIR}")
    print(f"  Chunk size       : {CHUNK_CONFIG.chunk_size} chars")
    print(f"  Chunk overlap    : {CHUNK_CONFIG.chunk_overlap} chars")
    print("=" * 70)
    print()

    # --- Run the ingestion pipeline ----------------------------------------
    documents, chunks = ingest_directory(
        directory=DOCUMENT_DIR,
        chunk_config=CHUNK_CONFIG,
        recursive=True,
    )

    if not documents:
        print("No documents were ingested.  Check that the source directory")
        print(f"contains supported files (PDF, DOCX, TXT, MD): {DOCUMENT_DIR}")
        sys.exit(0)

    # --- Document summary --------------------------------------------------
    print(f"Ingested {len(documents)} document(s):\n")
    for doc in documents:
        print(f"  [{doc.id[:8]}…]  {doc.filename}")
        print(f"             type      : {doc.metadata.file_type.upper()}")
        print(f"             characters: {doc.metadata.document_length:,}")
        print(f"             ingested  : {doc.metadata.ingestion_timestamp.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print()

    # --- Chunk summary -----------------------------------------------------
    print(f"Generated {len(chunks)} chunk(s) across all documents.\n")

    # Show up to 3 chunk previews per document
    doc_index = {doc.id: doc for doc in documents}
    shown_per_doc: dict[str, int] = {}
    MAX_PREVIEW_PER_DOC = 3

    print("Sample chunks (first few per document):")
    print("-" * 70)

    for chunk in chunks:
        count = shown_per_doc.get(chunk.document_id, 0)
        if count >= MAX_PREVIEW_PER_DOC:
            continue

        parent = doc_index[chunk.document_id]
        preview = chunk.text[:120].replace("\n", " ").strip()

        print(f"  Document : {parent.filename}")
        print(f"  Chunk    : #{chunk.chunk_index}  (chars {chunk.start_position}–{chunk.end_position})")
        print(f"  Preview  : {preview}…")
        print()

        shown_per_doc[chunk.document_id] = count + 1

    print("-" * 70)
    print("Done.")


if __name__ == "__main__":
    main()
