"""
config.py
---------
Central configuration hub for the PharmaIntelligence platform.

Import from here to access all configuration dataclasses in one place,
or import directly from each sub-package for more granular control.

Available configuration classes
--------------------------------
ChunkConfig     : Text chunking parameters (chunk_size, chunk_overlap).
EmbedderConfig  : Embedding model selection, batch size, normalisation.
LLMConfig       : Local LLM model name, temperature, token limits.
ReasoningConfig : Top-level RAG pipeline parameters (k, threshold, models).
"""

from __future__ import annotations

from pharma_intelligence.ingestion.chunker import ChunkConfig
from pharma_intelligence.indexing.embedder import EmbedderConfig
from pharma_intelligence.reasoning.llm import LLMConfig
from pharma_intelligence.reasoning.engine import ReasoningConfig

__all__ = [
    "ChunkConfig",
    "EmbedderConfig",
    "LLMConfig",
    "ReasoningConfig",
]
