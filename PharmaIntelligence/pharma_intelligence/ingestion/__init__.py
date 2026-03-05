# Ingestion package – public re-exports for convenience.
from .models import Document, DocumentChunk, DocumentMetadata
from .ingestor import ingest_directory, ingest_file
from .chunker import chunk_document, ChunkConfig

__all__ = [
    "Document",
    "DocumentChunk",
    "DocumentMetadata",
    "ingest_directory",
    "ingest_file",
    "chunk_document",
    "ChunkConfig",
]
