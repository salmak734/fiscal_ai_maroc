"""Gestion centralisée de l'état de session Streamlit (st.session_state).

Gère les espaces actifs, la séparation des rôles Utilisateur / Administrateur
et la synchronisation avec l'historique persistant des conversations.
"""

from __future__ import annotations

import hmac
import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from services.document_service import load_documents
from services.history_service import (
    delete_conversation as delete_persisted_conversation,
    get_conversation,
    load_conversations,
    rename_conversation as rename_persisted_conversation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
ADMIN_PASSWORD_ENV_KEY = "FISCAL_AI_ADMIN_PASSWORD"

PAGE_IDS = ("consultant", "bibliotheque")


def load_env_config() -> None:
    """Charge les variables d'environnement locales depuis `.env` sans écraser l'OS."""
    if ENV_PATH.is_file():
        load_dotenv(dotenv_path=ENV_PATH, override=False)


load_env_config()


def get_configured_admin_password() -> str:
    """Retourne le mot de passe Administrateur configuré dans `.env` ou `st.secrets`."""
    if not os.getenv(ADMIN_PASSWORD_ENV_KEY):
        load_env_config()
    val = (os.getenv(ADMIN_PASSWORD_ENV_KEY) or "").strip()
    if val:
        return val
    try:
        if ADMIN_PASSWORD_ENV_KEY in st.secrets:
            return str(st.secrets[ADMIN_PASSWORD_ENV_KEY] or "").strip()
    except Exception:
        pass
    return ""


def is_admin_authenticated() -> bool:
    """Indique si la session courante est authentifiée en mode Administrateur."""
    return bool(st.session_state.get("is_admin", False))


def init_session_state() -> None:
    """Initialise les données de session, les droits par défaut, le catalogue et l'historique."""
    load_env_config()

    if "is_admin" not in st.session_state:
        st.session_state.is_admin = False

    if "active_page" not in st.session_state or st.session_state.active_page not in PAGE_IDS:
        st.session_state.active_page = "consultant"

    if st.session_state.active_page == "bibliotheque" and not is_admin_authenticated():
        st.session_state.active_page = "consultant"

    if "documents" not in st.session_state:
        st.session_state.documents = load_documents()

    if "conversations" not in st.session_state:
        st.session_state.conversations = load_conversations()

    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = None

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []


def refresh_conversations() -> list[dict]:
    """Recharge la liste des conversations persistées (plus récentes en premier)."""
    convs = load_conversations()
    st.session_state.conversations = convs
    return convs


def select_conversation(conv_id: str) -> bool:
    """Ouvre une conversation existante et restaure tous ses messages dans l'ordre."""
    conv = get_conversation(conv_id)
    if not conv:
        return False
    st.session_state.active_conversation_id = conv["id"]
    st.session_state.chat_messages = list(conv.get("messages", []))
    st.session_state.active_page = "consultant"
    st.session_state.pop("confirm_delete_conv_id", None)
    st.session_state.pop("renaming_conv_id", None)
    return True


def start_new_conversation() -> None:
    """Ouvre une discussion vierge sans supprimer les conversations précédentes."""
    st.session_state.active_conversation_id = None
    st.session_state.chat_messages = []
    st.session_state.active_page = "consultant"
    st.session_state.pop("confirm_delete_conv_id", None)
    st.session_state.pop("renaming_conv_id", None)


def rename_conversation_state(conv_id: str, new_title: str) -> bool:
    """Renomme une conversation dans le stockage persistant et actualise la session."""
    ok = rename_persisted_conversation(conv_id, new_title)
    if ok:
        refresh_conversations()
        st.session_state.pop("renaming_conv_id", None)
    return ok


def delete_conversation_state(conv_id: str) -> bool:
    """Supprime une conversation du stockage persistant et nettoie la session si active."""
    ok = delete_persisted_conversation(conv_id)
    if ok:
        refresh_conversations()
        if st.session_state.get("active_conversation_id") == conv_id:
            st.session_state.active_conversation_id = None
            st.session_state.chat_messages = []
        st.session_state.pop("confirm_delete_conv_id", None)
        st.session_state.pop("renaming_conv_id", None)
    return ok


def authenticate_admin(password: str) -> bool:
    """Vérifie le mot de passe Administrateur via comparaison sécurisée (`hmac.compare_digest`)."""
    expected = get_configured_admin_password()
    provided = (password or "").strip()

    if not expected or not provided:
        st.session_state.is_admin = False
        return False

    if hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        st.session_state.is_admin = True
        return True

    st.session_state.is_admin = False
    return False


def logout_admin() -> None:
    """Déconnecte l'Administrateur et redirige immédiatement vers le Consultant fiscal."""
    st.session_state.is_admin = False
    st.session_state.active_page = "consultant"


def refresh_documents() -> list[dict]:
    """Recharge la liste des documents depuis le catalogue persistant sur disque."""
    docs = load_documents()
    st.session_state.documents = docs
    return docs


def navigate_to(page_id: str) -> bool:
    """Change l'espace actif en vérifiant les droits d'accès Administrateur."""
    if page_id not in PAGE_IDS:
        return False
    if page_id == "bibliotheque" and not is_admin_authenticated():
        st.session_state.active_page = "consultant"
        return False
    st.session_state.active_page = page_id
    return True


def reset_conversation() -> None:
    """Alias rétrocompatible vers `start_new_conversation()`."""
    start_new_conversation()
