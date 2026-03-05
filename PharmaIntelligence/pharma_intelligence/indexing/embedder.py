"""
embedder.py
-----------
Offline dense embedding generation for DocumentChunk objects.

The Embedder wraps a locally-installed sentence-transformers model.
No network calls are made at inference time – the model weights are
downloaded once by sentence-transformers and then cached on disk.

Default model
-------------
``sentence-transformers/all-MiniLM-L6-v2``

This model was chosen for the prototype because:
  - It is small (~22 MB) and fast on CPU.
  - It produces 384-dimensional embeddings that balance quality and speed.
  - It is one of the most widely benchmarked open-source bi-encoders.
  - It can be replaced by any other sentence-transformers compatible model
    without changing the public interface.

Public interface
----------------
``EmbedderConfig``
    Configuration dataclass – model name, batch size, normalisation flag.

``Embedder``
    Main class.  Lazily loads the model on first use.

    embed_text(text: str) -> np.ndarray
        Embed a single string. Returns a float32 vector.

    embed_texts(texts: list[str]) -> np.ndarray
        Embed a batch of strings. Returns a 2-D float32 array.

    embed_chunks(chunks, doc_map) -> list[IndexedChunk]
        High-level helper: embed a list of DocumentChunks and wrap each
        result in an IndexedChunk ready for the vector index.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from pharma_intelligence.ingestion.models import Document, DocumentChunk
from .models import IndexedChunk

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EmbedderConfig
# ---------------------------------------------------------------------------

@dataclass
class EmbedderConfig:
    """
    Configuration for the Embedder.

    Attributes
    ----------
    model_name  : Any model identifier accepted by sentence-transformers
                  (HuggingFace repo name or local path).
                  Defaults to the lightweight all-MiniLM-L6-v2 model.
    batch_size  : Number of texts encoded in a single forward pass.
                  Larger batches are faster on GPU; smaller batches are
                  safer on CPU-only machines with limited RAM.
    normalize   : If True, L2-normalise every embedding before returning
                  it.  Normalised embeddings allow cosine similarity to be
                  computed as a plain dot product, which maps to FAISS's
                  IndexFlatIP.  Keep True (the default) unless you need
                  raw euclidean distance semantics.
    device      : Inference device passed to sentence-transformers.
                  ``None`` lets the library auto-select (CPU / CUDA / MPS).
    """

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize: bool = True
    device: str | None = None


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------

class Embedder:
    """
    Generates dense vector embeddings using a local sentence-transformers model.

    The underlying model is loaded lazily on the first call to any embed
    method, so constructing an Embedder is cheap.

    Parameters
    ----------
    config : EmbedderConfig
        Controls model selection, batching, and normalisation.
        Defaults to EmbedderConfig() if not provided.
    """

    def __init__(self, config: EmbedderConfig | None = None) -> None:
        self.config = config or EmbedderConfig()
        self._model = None  # loaded lazily

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _load_model(self) -> None:
        """
        Load the sentence-transformers model into memory.

        Called automatically on the first embed request.  Separated into
        its own method so that it can be tested in isolation and so that
        the import error message is clear.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for embedding generation. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        logger.info(
            "Loading embedding model '%s' (device=%s)…",
            self.config.model_name,
            self.config.device or "auto",
        )
        self._model = SentenceTransformer(
            self.config.model_name,
            device=self.config.device,
        )
        logger.info("Model loaded.  Embedding dimension: %d", self.embedding_dim)

    @property
    def model(self):
        """Return the underlying SentenceTransformer, loading it if needed."""
        if self._model is None:
            self._load_model()
        return self._model

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the vectors produced by this model."""
        return self.model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------
    # Core embedding methods
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single string and return a 1-D float32 numpy array.

        Parameters
        ----------
        text : The text to encode.

        Returns
        -------
        np.ndarray
            Shape (embedding_dim,), dtype float32.
            L2-normalised when config.normalize is True.
        """
        result = self.embed_texts([text])
        return result[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of strings in batches.

        Parameters
        ----------
        texts : List of strings to encode.

        Returns
        -------
        np.ndarray
            Shape (len(texts), embedding_dim), dtype float32.
            Each row is L2-normalised when config.normalize is True.
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        logger.debug("Embedding %d text(s) in batches of %d", len(texts), self.config.batch_size)

        # sentence-transformers handles batching internally.
        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
        )

        # Ensure float32 regardless of what the model returns.
        return vectors.astype(np.float32)

    # ------------------------------------------------------------------
    # High-level helper
    # ------------------------------------------------------------------

    def embed_chunks(
        self,
        chunks: list[DocumentChunk],
        doc_map: dict[str, Document],
    ) -> list[IndexedChunk]:
        """
        Embed a list of DocumentChunks and wrap each result in an IndexedChunk.

        Parameters
        ----------
        chunks  : DocumentChunk objects to embed.
        doc_map : Mapping from document_id → Document.  Used to enrich
                  IndexedChunk with the document filename for downstream
                  display.  Only the Document.filename field is accessed.

        Returns
        -------
        list[IndexedChunk]
            One IndexedChunk per input chunk, in the same order.

        Notes
        -----
        All texts are extracted first, then encoded in a single batched
        call to minimise per-call overhead.
        """
        if not chunks:
            logger.warning("embed_chunks called with an empty chunk list.")
            return []

        logger.info("Embedding %d chunk(s) using model '%s'…", len(chunks), self.config.model_name)

        # Extract text in order; keep chunks aligned with their index.
        texts = [c.text for c in chunks]
        vectors = self.embed_texts(texts)

        indexed: list[IndexedChunk] = []
        for chunk, vector in zip(chunks, vectors):
            indexed.append(
                IndexedChunk(
                    chunk=chunk,
                    embedding=vector,
                    model_name=self.config.model_name,
                )
            )

        logger.info("Embedding complete – %d IndexedChunk(s) produced.", len(indexed))
        return indexed
