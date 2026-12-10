"""Façade du Consultant fiscal déléguant intégralement au moteur RAG local.

Ce module remplace l'ancienne simulation locale tout en préservant une interface
simple pour `pages/consultant.py` et d'éventuels scripts externes.
"""

from __future__ import annotations

from collections.abc import Generator

from services.llm_service import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_MODEL,
    check_llm_status,
    check_ollama_status,
    get_active_model_name,
    get_active_provider,
)
from services.rag_service import (
    RagAnswer,
    RagPreparedTurn,
    RagSource,
    answer_fiscal_question,
    prepare_rag_turn,
    stream_rag_answer,
)

__all__ = [
    "DEFAULT_GROQ_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "RagAnswer",
    "RagPreparedTurn",
    "RagSource",
    "answer_fiscal_question",
    "check_llm_status",
    "check_ollama_status",
    "generate_chat_reply",
    "get_active_model_name",
    "get_active_provider",
    "prepare_rag_turn",
    "stream_rag_answer",
]


def generate_chat_reply(
    question: str,
    history: list[dict] | None = None,
    filters: dict | None = None,
    top_k: int | None = None,
    min_score: float = 0.45,
) -> RagAnswer:
    """Génère une réponse fiscale sourcée via ChromaDB + moteur IA actif (Groq ou Ollama)."""
    return answer_fiscal_question(
        question=question,
        chat_history=history,
        filters=filters,
        top_k=top_k,
        min_score=min_score,
    )


def stream_chat_reply(prepared: RagPreparedTurn) -> Generator[str, None, None]:
    """Streame la réponse préparée par `prepare_rag_turn`."""
    yield from stream_rag_answer(prepared)
