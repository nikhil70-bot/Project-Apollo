"""
llm.py
------
Local language model client for offline answer generation.

This module wraps the Ollama Python library, which provides a clean
interface to locally-running Ollama models (llama3, mistral, phi3, etc.).

Why Ollama?
-----------
- Ollama runs entirely on the local machine – no cloud, no internet needed
  at inference time.
- Model weights are stored locally (~4–8 GB per model) and cached between
  runs.
- The Python ``ollama`` package communicates with the Ollama server over
  localhost HTTP (127.0.0.1:11434) – no data leaves the machine.
- The server can be started with a single ``ollama serve`` command.
- Dozens of open-source models are supported (Llama 3, Mistral, Phi-3,
  Gemma 2, etc.).

Public interface
----------------
``LLMConfig``
    Configuration: model name, host, temperature, timeout, max tokens.

``LLMClient``
    Wraps the Ollama chat API.

    chat(messages: list[dict]) -> str
        Send a message list and return the model's text response.

    is_available() -> bool
        Return True if the Ollama server is reachable and the model
        is available locally.

Swappability
------------
The ``LLMClient`` class is the only place in the codebase that knows
about Ollama.  To replace Ollama with another local runtime (e.g.
llama-cpp-python, llamafile, LM Studio, etc.), only this file needs
to change.  The ReasoningEngine depends on ``LLMClient.chat()`` only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLMConfig
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    """
    Configuration for the local language model client.

    Attributes
    ----------
    model_name   : Ollama model identifier.  The model must already be
                   pulled locally (``ollama pull <model>``).
                   Recommended starters:
                     - "llama3.2"     (4 GB, general purpose, fast)
                     - "mistral"      (4 GB, strong instruction following)
                     - "phi3"         (2 GB, lightweight, good for CPU)
                     - "gemma2:2b"    (1.6 GB, very fast on CPU)
    ollama_host  : Base URL of the Ollama server.
                   Default is the standard localhost port.
    temperature  : Sampling temperature (0.0 = deterministic,
                   higher = more creative).  Use low values for
                   research tasks where accuracy matters.
    max_tokens   : Maximum number of tokens in the generated response.
    timeout      : HTTP request timeout in seconds.
    """

    model_name: str = "mistral"
    ollama_host: str = "http://127.0.0.1:11434"
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout: int = 120


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Thin wrapper around the Ollama Python client.

    Parameters
    ----------
    config : LLMConfig.  Defaults to LLMConfig() if not provided.
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._client = None  # loaded lazily

    # ------------------------------------------------------------------
    # Lazy client initialisation
    # ------------------------------------------------------------------

    def _get_client(self):
        """
        Return the Ollama client instance, creating it on first call.

        Raises
        ------
        ImportError  : If the ``ollama`` package is not installed.
        """
        if self._client is not None:
            return self._client

        try:
            import ollama
        except ImportError as exc:
            raise ImportError(
                "The 'ollama' package is required for local LLM inference.\n"
                "Install it with: pip install ollama\n"
                "Also ensure the Ollama server is running: ollama serve\n"
                "And that the model is pulled: ollama pull llama3.2"
            ) from exc

        self._client = ollama.Client(host=self.config.ollama_host)
        return self._client

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def chat(self, messages: list[dict[str, str]]) -> str:
        """
        Send a list of chat messages to the model and return the response text.

        Parameters
        ----------
        messages : List of ``{"role": …, "content": …}`` dicts.
                   Typically [system, user] for a single-turn RAG call.

        Returns
        -------
        str
            The model's response text (stripped of leading/trailing whitespace).

        Raises
        ------
        RuntimeError   : If the Ollama server is unreachable or the model
                         is not available locally.
        """
        client = self._get_client()

        logger.debug(
            "Sending %d message(s) to model '%s'…",
            len(messages),
            self.config.model_name,
        )

        try:
            response = client.chat(
                model=self.config.model_name,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            )
            # ollama >= 0.4 returns a typed ChatResponse object; use attribute access.
            text = response.message.content.strip()
            logger.debug("Model returned %d characters.", len(text))
            return text

        except Exception as exc:
            raise RuntimeError(
                f"Ollama inference failed for model '{self.config.model_name}'.\n"
                f"Ensure the Ollama server is running ('ollama serve') and that "
                f"the model is available ('ollama pull {self.config.model_name}').\n"
                f"Error: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """
        Return True if the Ollama server is reachable and the configured
        model is available locally.

        Does not raise; returns False on any failure so callers can
        degrade gracefully.
        """
        try:
            client = self._get_client()
            models_response = client.list()
            # ollama >= 0.4 returns a typed ListResponse with a .models attribute.
            available = [m.model for m in models_response.models]
            model_base = self.config.model_name.split(":")[0]
            is_present = any(
                model_base in name for name in available
            )
            if not is_present:
                logger.warning(
                    "Model '%s' not found locally.  "
                    "Run: ollama pull %s",
                    self.config.model_name,
                    self.config.model_name,
                )
            return is_present
        except Exception as exc:
            logger.warning("Ollama availability check failed: %s", exc)
            return False
