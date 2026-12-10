"""Espace principal : Interface conversationnelle minimaliste de Fiscal AI."""

from __future__ import annotations

from datetime import datetime
import html
from pathlib import Path
import re

import streamlit as st
import streamlit.components.v1 as components

from components.cards import render_rag_source_card
from services.assistant_service import prepare_rag_turn, stream_chat_reply
from services.document_service import resolve_document_path
from services.history_service import append_message, create_conversation
from services.state import refresh_conversations

_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")

_ASSISTANT_BADGE_SVG = """
<svg width="14" height="14" viewBox="0 0 24 24" fill="none"
     xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M12 3L4 7V12C4 16.97 7.42 21.48 12 22.5C16.58 21.48 20 16.97 20 12V7L12 3Z"
        stroke="white" stroke-width="2.2" stroke-linejoin="round"/>
  <path d="M8.5 12.2L10.8 14.5L15.8 9.5"
        stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


@st.cache_data(show_spinner=False, max_entries=16)
def _load_pdf_bytes(resolved_path: str) -> bytes | None:
    """Charge les octets d'un PDF original depuis le disque pour téléchargement."""
    path = resolve_document_path(resolved_path) or Path(resolved_path)
    if not path.is_file():
        return None
    try:
        return path.read_bytes()
    except OSError:
        return None


def _is_rtl_text(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def _render_user_message(content: str, timestamp: str = "") -> None:
    """Affiche un message utilisateur aligné à droite dans une bulle gris clair."""
    safe_text = html.escape(content or "").replace("\n", "<br/>")
    dir_attr = ' dir="rtl"' if _is_rtl_text(content) else ""
    time_html = (
        f'<div class="chat-bubble-user-time">{html.escape(timestamp)}</div>'
        if timestamp
        else ""
    )
    st.markdown(
        f"""
        <div class="chat-row chat-row-user">
            <div class="chat-bubble-user"{dir_attr}>
                <div class="chat-bubble-user-text">{safe_text}</div>
                {time_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_header(timestamp: str = "") -> None:
    """Affiche l'en-tête discret aligné à gauche d'une réponse Fiscal AI."""
    time_html = (
        f'<span class="chat-assistant-time">{html.escape(timestamp)}</span>'
        if timestamp
        else ""
    )
    st.markdown(
        f"""
        <div class="chat-assistant-header">
            <span class="chat-assistant-avatar">{_ASSISTANT_BADGE_SVG}</span>
            <span class="chat-assistant-name">Fiscal AI</span>
            {time_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sources_expander(
    sources: list[dict],
    msg_key: str,
) -> None:
    """Affiche le bloc repliable (toujours replié par défaut) des sources ChromaDB."""
    if not sources:
        return

    count = len(sources)
    label = (
        f"Sources documentaires utilisées ({count} passage{'s' if count > 1 else ''})"
    )
    with st.expander(label, expanded=False, icon=":material/description:"):
        for src_idx, src in enumerate(sources):
            render_rag_source_card(src)

            file_path = str(src.get("file_path") or "").strip()
            doc_name = str(src.get("document_name") or "document.pdf").strip()
            pdf_bytes = _load_pdf_bytes(file_path) if file_path else None

            if pdf_bytes is not None:
                st.download_button(
                    label="Ouvrir / Télécharger le PDF original",
                    data=pdf_bytes,
                    file_name=doc_name,
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    key=f"dl_rag_pdf_{msg_key}_{src_idx}",
                    width="stretch",
                )
            else:
                st.caption("Fichier PDF original introuvable sur le disque.")


def _scroll_to_bottom() -> None:
    """Défile automatiquement vers le dernier message du fil de conversation."""
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            const anchor = doc.getElementById('fiscal-chat-bottom-anchor');
            if (anchor) {
                anchor.scrollIntoView({ behavior: 'smooth', block: 'end' });
            }
        })();
        </script>
        """,
        height=0,
    )


def render() -> None:
    """Affiche l'espace conversationnel épuré, centré exclusivement sur le chat."""
    messages = st.session_state.get("chat_messages", [])
    active_conv_id = st.session_state.get("active_conversation_id")

    user_input = st.chat_input("Posez votre question fiscale…")
    incoming_question = (user_input or "").strip()

    # Fil de conversation existant
    if messages:
        for idx, msg in enumerate(messages):
            msg_key = str(msg.get("id") or f"{active_conv_id or 'tmp'}_{idx}")
            role = msg.get("role", "assistant")
            content = str(msg.get("content") or "")
            timestamp = str(msg.get("timestamp") or "")

            if role == "user":
                _render_user_message(content, timestamp=timestamp)
            else:
                with st.container():
                    _render_assistant_header(timestamp=timestamp)
                    st.markdown(content)
                    if msg.get("sources"):
                        _render_sources_expander(
                            sources=msg["sources"],
                            msg_key=msg_key,
                        )
                    st.markdown('<div class="chat-assistant-spacer"></div>', unsafe_allow_html=True)
    elif not incoming_question:
        # Espace vierge minimaliste et épuré (aucun titre, badge ni texte d'accueil)
        st.markdown('<div class="chat-empty-canvas"></div>', unsafe_allow_html=True)

    # Traitement en temps réel d'une nouvelle question avec streaming et persistance
    if incoming_question:
        history_before = list(messages)
        timestamp = datetime.now().strftime("%H:%M")

        # Crée la conversation persistante uniquement à l'envoi du 1er message
        if not active_conv_id:
            created = create_conversation(first_question=incoming_question)
            active_conv_id = created["id"]
            st.session_state.active_conversation_id = active_conv_id

        # Enregistre et affiche immédiatement le message utilisateur (à droite, bulle gris clair)
        user_msg = append_message(
            conv_id=active_conv_id,
            role="user",
            content=incoming_question,
            timestamp=timestamp,
        )
        st.session_state.chat_messages.append(user_msg)
        _render_user_message(incoming_question, timestamp=timestamp)

        # Prépare et streame la réponse de Fiscal AI (à gauche, sur le fond principal)
        with st.container():
            _render_assistant_header(timestamp=timestamp)
            with st.spinner("Analyse fiscale en cours…"):
                prepared = prepare_rag_turn(
                    question=incoming_question,
                    chat_history=history_before,
                )

            if prepared.ready_for_llm:
                full_response = str(st.write_stream(stream_chat_reply(prepared)))
            else:
                full_response = prepared.direct_content or ""
                st.markdown(full_response)

            sources_dicts = [src.to_dict() for src in prepared.sources]
            assistant_msg = append_message(
                conv_id=active_conv_id,
                role="assistant",
                content=full_response,
                timestamp=timestamp,
                sources=sources_dicts,
                has_sufficient_sources=prepared.has_sufficient_sources,
                model_name=prepared.model_name,
            )
            st.session_state.chat_messages.append(assistant_msg)

            _render_sources_expander(
                sources=sources_dicts,
                msg_key=str(assistant_msg.get("id") or "new"),
            )
            st.markdown('<div class="chat-assistant-spacer"></div>', unsafe_allow_html=True)

        refresh_conversations()
        st.session_state.scroll_chat_bottom = True
        st.rerun()

    st.markdown('<div id="fiscal-chat-bottom-anchor"></div>', unsafe_allow_html=True)
    if st.session_state.pop("scroll_chat_bottom", False):
        _scroll_to_bottom()
