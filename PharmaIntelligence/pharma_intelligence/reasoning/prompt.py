"""
prompt.py
---------
Prompt construction for the RAG answer generation pipeline.

This module is responsible for converting:
  - a user query string
  - a list of RetrievalResult evidence chunks

into a complete prompt that can be sent to the local language model.

Design principles
-----------------
1. The system instruction clearly defines the model's role as a
   *document research assistant*, not a general conversational AI.
2. Evidence chunks are presented with explicit labels (source document,
   chunk index, character range) so the model can cite them precisely.
3. The model is explicitly instructed to:
   - ground every claim in the supplied evidence
   - avoid speculation and unsupported statements
   - return a JSON object with defined fields
4. The JSON output contract is specified in the system prompt, making
   parsing deterministic and independent of model verbosity.

Public interface
----------------
``PromptBuilder``
    build_system_prompt()       → str
    build_user_prompt(query, results) → str
    format_evidence_block(results)    → str
"""

from __future__ import annotations

from pharma_intelligence.retrieval.models import RetrievalResult


# ---------------------------------------------------------------------------
# Evidence block formatting
# ---------------------------------------------------------------------------

def _format_evidence_block(results: list[RetrievalResult]) -> str:
    """
    Render a numbered list of evidence chunks suitable for inclusion in a
    language model prompt.

    Each chunk is labelled with:
      [E1], [E2], … – reference labels the model uses when citing evidence.
      Document filename, chunk index, character range.
      The full chunk text.

    Parameters
    ----------
    results : Ranked RetrievalResult objects from the retrieval engine.

    Returns
    -------
    str
        Formatted multi-line string ready for embedding in a prompt.
    """
    if not results:
        return "No evidence retrieved."

    lines: list[str] = []
    for i, r in enumerate(results, start=1):
        lines.append(
            f"[E{i}] Source: {r.document_filename} "
            f"| Chunk #{r.chunk_index} "
            f"| Chars {r.start_position}–{r.end_position} "
            f"| Score: {r.score:.4f}"
        )
        lines.append(r.text.strip())
        lines.append("")  # blank line between evidence items

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# PromptBuilder
# ---------------------------------------------------------------------------

class PromptBuilder:
    """
    Constructs system and user prompts for the RAG reasoning step.

    The builder is stateless; all methods are pure functions on their
    inputs.  A single instance can be reused for every query.
    """

    # ------------------------------------------------------------------
    # System prompt
    # ------------------------------------------------------------------

    @staticmethod
    def build_system_prompt() -> str:
        """
        Return the system instruction sent to the language model.

        The instruction:
        - defines the model's role as a document research assistant
        - mandates evidence-grounded answers
        - prohibits speculation and hallucination
        - specifies the exact JSON output format expected
        """
        return (
            "You are a document research assistant for an enterprise pharmaceutical "
            "intelligence platform.\n\n"

            "Your role is to analyze internal documents and produce structured, "
            "evidence-backed research summaries.\n\n"

            "RULES:\n"
            "1. Answer ONLY using information present in the provided evidence chunks.\n"
            "2. Do NOT speculate, infer, or add information not found in the evidence.\n"
            "3. If the evidence does not contain enough information to answer the "
            "question, state that clearly in the summary.\n"
            "4. Cite evidence using the reference labels provided (e.g. [E1], [E2]).\n"
            "5. Be concise and factual. This is a research tool, not a chatbot.\n\n"

            "OUTPUT FORMAT:\n"
            "Return a valid JSON object with exactly these fields:\n"
            "{\n"
            '  "answer_summary": "<concise paragraph summarising the answer, '
            'citing evidence labels>",\n'
            '  "key_findings": [\n'
            '    "<finding 1, citing [E1] etc.>",\n'
            '    "<finding 2>",\n'
            '    "..."\n'
            "  ]\n"
            "}\n\n"
            "Do not include any text before or after the JSON object."
        )

    # ------------------------------------------------------------------
    # User prompt
    # ------------------------------------------------------------------

    @staticmethod
    def build_user_prompt(
        query: str,
        results: list[RetrievalResult],
    ) -> str:
        """
        Build the user-turn prompt containing the evidence and question.

        Parameters
        ----------
        query   : The original user question.
        results : Ranked evidence chunks from the retrieval engine.

        Returns
        -------
        str
            The complete user-turn message to send to the model.
        """
        evidence_block = _format_evidence_block(results)

        return (
            f"EVIDENCE:\n"
            f"{evidence_block}\n\n"
            f"QUESTION:\n"
            f"{query}\n\n"
            "Answer using only the evidence above. "
            "Return your response as a JSON object exactly as specified."
        )

    # ------------------------------------------------------------------
    # Convenience: full prompt as a list of chat messages
    # ------------------------------------------------------------------

    def build_messages(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> list[dict[str, str]]:
        """
        Build the full chat message list for the language model.

        Returns a list in the standard ``[{role, content}, …]`` format
        accepted by Ollama's chat endpoint and OpenAI-compatible APIs.

        Parameters
        ----------
        query   : User query string.
        results : Retrieved evidence chunks.

        Returns
        -------
        list[dict[str, str]]
            [{"role": "system", "content": …},
             {"role": "user",   "content": …}]
        """
        return [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user",   "content": self.build_user_prompt(query, results)},
        ]
