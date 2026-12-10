"""Service d'historique des conversations strictement isolé par session utilisateur.

Confidentialité multi-utilisateurs :
- Aucun fichier JSON partagé sur le serveur (`data/history/conversations.json` ou `/tmp`).
- Chaque session navigateur dispose de son propre stockage isolé dans `st.session_state`
  sous la clé dédiée `_fiscal_ai_session_conversations`.
- Un visiteur ne voit jamais les questions, titres ou réponses d'un autre utilisateur.
- Identifiants uniques par conversation (`conv_...`) et par message (`msg_...`).
- Génération automatique du titre à partir de la première question, renommage et
  suppression avec confirmation.
- Aucun mot de passe administrateur ni clé API n'est jamais enregistré ici.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import sys
import uuid

SESSION_HISTORY_KEY = "_fiscal_ai_session_conversations"
DEFAULT_CONVERSATION_TITLE = "Nouvelle conversation"
MAX_TITLE_LENGTH = 56

# Repli strictement en mémoire hors exécution Streamlit (scripts/tests CLI uniquement)
_CLI_MEMORY_STORE: dict = {"version": 1, "conversations": []}


def _get_session_store(store: dict | None = None) -> dict:
    """Retourne le stockage isolé de la session Streamlit courante (jamais partagé sur disque)."""
    if store is not None:
        store.setdefault("version", 1)
        store.setdefault("conversations", [])
        return store

    if "streamlit" in sys.modules:
        try:
            import streamlit as st
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            if get_script_run_ctx() is not None:
                if SESSION_HISTORY_KEY not in st.session_state or not isinstance(
                    st.session_state[SESSION_HISTORY_KEY], dict
                ):
                    st.session_state[SESSION_HISTORY_KEY] = {
                        "version": 1,
                        "conversations": [],
                    }
                payload = st.session_state[SESSION_HISTORY_KEY]
                if not isinstance(payload.get("conversations"), list):
                    payload["conversations"] = []
                return payload
        except Exception:
            pass

    if not isinstance(_CLI_MEMORY_STORE.get("conversations"), list):
        _CLI_MEMORY_STORE["conversations"] = []
    return _CLI_MEMORY_STORE


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_conversation_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"conv_{stamp}_{uuid.uuid4().hex[:6]}"


def _new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:8]}"


def generate_conversation_title(first_question: str, max_len: int = MAX_TITLE_LENGTH) -> str:
    """Crée un titre automatique lisible à partir de la première question utilisateur."""
    cleaned = re.sub(r"\s+", " ", (first_question or "").strip())
    if not cleaned:
        return DEFAULT_CONVERSATION_TITLE
    if len(cleaned) <= max_len:
        return cleaned
    clipped = cleaned[: max_len - 1]
    last_space = clipped.rfind(" ")
    if last_space > int(max_len * 0.55):
        clipped = clipped[:last_space]
    return clipped.rstrip(" ,;:-") + "…"


def load_conversations(
    history_path: Path | None = None,
    *,
    store: dict | None = None,
) -> list[dict]:
    """Retourne les conversations de la session courante, les plus récentes en premier."""
    del history_path  # Jamais de lecture fichier globale partagée
    payload = _get_session_store(store)
    convs = [c for c in payload.get("conversations", []) if isinstance(c, dict) and c.get("id")]
    convs.sort(
        key=lambda c: (str(c.get("updated_at") or ""), str(c.get("created_at") or "")),
        reverse=True,
    )
    return convs


def get_conversation(
    conv_id: str,
    history_path: Path | None = None,
    *,
    store: dict | None = None,
) -> dict | None:
    """Retourne une conversation complète de la session courante par son identifiant."""
    del history_path
    if not conv_id:
        return None
    for conv in _get_session_store(store).get("conversations", []):
        if conv.get("id") == conv_id:
            return conv
    return None


def create_conversation(
    first_question: str | None = None,
    title: str | None = None,
    history_path: Path | None = None,
    *,
    store: dict | None = None,
) -> dict:
    """Crée une nouvelle conversation isolée dans la session utilisateur courante."""
    del history_path
    now = _now_iso()
    resolved_title = (
        title.strip()
        if title and title.strip()
        else generate_conversation_title(first_question or "")
    )
    conv = {
        "id": _new_conversation_id(),
        "title": resolved_title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    payload = _get_session_store(store)
    payload.setdefault("conversations", []).insert(0, conv)
    return conv


def _sanitize_sources_for_storage(sources: list[dict] | None) -> list[dict]:
    """Ne conserve que les métadonnées documentaires utiles (jamais de secret)."""
    if not sources:
        return []
    allowed_keys = (
        "chunk_id",
        "document_id",
        "document_name",
        "short_label",
        "legal_reference",
        "document_type",
        "category",
        "year",
        "legal_status",
        "source_nature",
        "authority_rank",
        "authority_label",
        "article",
        "page_number",
        "page_label",
        "extraction_method",
        "score",
        "excerpt",
        "file_path",
    )
    clean_list: list[dict] = []
    for src in sources:
        if isinstance(src, dict):
            clean_list.append({k: src[k] for k in allowed_keys if k in src})
    return clean_list


def append_message(
    conv_id: str,
    role: str,
    content: str,
    timestamp: str | None = None,
    sources: list[dict] | None = None,
    has_sufficient_sources: bool | None = None,
    model_name: str | None = None,
    history_path: Path | None = None,
    *,
    store: dict | None = None,
) -> dict:
    """Ajoute un message identifié à une conversation de la session courante."""
    del history_path
    if role not in ("user", "assistant"):
        raise ValueError(f"Rôle de message invalide : {role}")

    payload = _get_session_store(store)
    target_conv: dict | None = None
    for conv in payload.get("conversations", []):
        if conv.get("id") == conv_id:
            target_conv = conv
            break

    if target_conv is None:
        raise KeyError(f"Conversation introuvable : {conv_id}")

    now = _now_iso()
    msg: dict = {
        "id": _new_message_id(),
        "role": role,
        "content": str(content),
        "timestamp": timestamp or datetime.now().strftime("%H:%M"),
        "created_at": now,
    }
    if role == "assistant":
        msg["sources"] = _sanitize_sources_for_storage(sources)
        if has_sufficient_sources is not None:
            msg["has_sufficient_sources"] = bool(has_sufficient_sources)
        if model_name:
            msg["model_name"] = str(model_name)

    target_conv.setdefault("messages", []).append(msg)
    target_conv["updated_at"] = now

    if (
        role == "user"
        and (
            not target_conv.get("title")
            or target_conv.get("title") == DEFAULT_CONVERSATION_TITLE
        )
    ):
        target_conv["title"] = generate_conversation_title(content)

    return msg


def rename_conversation(
    conv_id: str,
    new_title: str,
    history_path: Path | None = None,
    *,
    store: dict | None = None,
) -> bool:
    """Renomme une conversation de la session courante sans perturber son ordre."""
    del history_path
    cleaned = re.sub(r"\s+", " ", (new_title or "").strip())
    if not conv_id or not cleaned:
        return False

    payload = _get_session_store(store)
    for conv in payload.get("conversations", []):
        if conv.get("id") == conv_id:
            conv["title"] = cleaned[:80]
            return True
    return False


def delete_conversation(
    conv_id: str,
    history_path: Path | None = None,
    *,
    store: dict | None = None,
) -> bool:
    """Supprime une conversation de la session courante par son identifiant."""
    del history_path
    if not conv_id:
        return False

    payload = _get_session_store(store)
    existing = payload.get("conversations", [])
    remaining = [c for c in existing if c.get("id") != conv_id]
    if len(remaining) == len(existing):
        return False

    payload["conversations"] = remaining
    return True
