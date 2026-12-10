"""Point d'entrée de Fiscal AI.

Application minimaliste de conseil fiscal marocain structurée autour de deux
espaces et deux profils :
1. Consultant fiscal (page d'accueil par défaut — accessible en mode Utilisateur).
2. Bibliothèque documentaire (gestion des PDF — strictement réservée au mode Administrateur).
"""

from __future__ import annotations

import streamlit as st

from components.layout import load_custom_css
from components.sidebar import render_sidebar
from pages import render_bibliotheque, render_consultant
from services.embedding_service import warmup_embedding_model
from services.state import (
    init_session_state,
    is_admin_authenticated,
    load_env_config,
)
from services.vector_service import warmup_vector_store

PAGE_RENDERERS = {
    "consultant": render_consultant,
    "bibliotheque": render_bibliotheque,
}


@st.cache_resource(show_spinner=False)
def _warmup_rag_resources() -> dict[str, int | bool]:
    """Précharge une seule fois par conteneur le modèle fastembed et la collection ChromaDB."""
    emb_ready = False
    chunks_count = 0
    try:
        emb_ready = warmup_embedding_model()
    except Exception:
        emb_ready = False
    try:
        chunks_count = warmup_vector_store()
    except Exception:
        chunks_count = 0
    return {"embedding_ready": emb_ready, "chunks_count": chunks_count}


def resolve_authorized_page(requested_page: str) -> tuple[str, str | None]:
    """Vérifie le droit d'accès à la page demandée et bloque `bibliotheque` hors mode Admin."""
    if requested_page == "bibliotheque" and not is_admin_authenticated():
        return (
            "consultant",
            "Accès restreint : la Bibliothèque documentaire est réservée à l'Administrateur. "
            "Connectez-vous via le volet « Accès Administrateur » de la barre latérale.",
        )
    if requested_page not in PAGE_RENDERERS:
        return "consultant", None
    return requested_page, None


def main() -> None:
    """Initialise et affiche l'interface Streamlit de Fiscal AI."""
    load_env_config()
    st.set_page_config(
        page_title="Fiscal AI — Consultant fiscal Maroc",
        page_icon=":material/account_balance:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    load_custom_css()
    render_sidebar()
    _warmup_rag_resources()

    requested_page = st.session_state.get("active_page", "consultant")
    authorized_page, denial_msg = resolve_authorized_page(requested_page)
    if denial_msg:
        st.session_state.active_page = authorized_page
        st.warning(denial_msg, icon=":material/lock:")

    renderer = PAGE_RENDERERS.get(authorized_page, render_consultant)
    renderer()


if __name__ == "__main__":
    main()
