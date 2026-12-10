"""Barre latérale minimaliste centrée sur l'historique des conversations et l'accès Admin."""

from __future__ import annotations

import streamlit as st

from services.state import (
    authenticate_admin,
    delete_conversation_state,
    get_configured_admin_password,
    is_admin_authenticated,
    logout_admin,
    navigate_to,
    refresh_conversations,
    rename_conversation_state,
    select_conversation,
    start_new_conversation,
)

_LOGO_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none"
     xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <path d="M12 3L4 7V12C4 16.97 7.42 21.48 12 22.5C16.58 21.48 20 16.97 20 12V7L12 3Z"
        stroke="white" stroke-width="2" stroke-linejoin="round"/>
  <path d="M8.5 12.2L10.8 14.5L15.8 9.5"
        stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def _truncate_title(title: str, max_len: int = 30) -> str:
    cleaned = (title or "Conversation").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def render_sidebar() -> None:
    """Affiche le logo, Nouvelle conversation, l'Historique persistant et l'Accès Administrateur."""
    is_admin = is_admin_authenticated()
    active_page = st.session_state.get("active_page", "consultant")
    if active_page == "bibliotheque" and not is_admin:
        active_page = "consultant"

    active_conv_id = st.session_state.get("active_conversation_id")
    conversations = refresh_conversations()
    confirm_delete_id = st.session_state.get("confirm_delete_conv_id")

    with st.sidebar:
        # 1. Logo Fiscal AI
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-logo-box">{_LOGO_SVG}</div>
                <div>
                    <div class="sidebar-brand-title">Fiscal AI</div>
                    <div class="sidebar-brand-sub">Fiscalité marocaine</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Bouton Nouvelle conversation
        if st.button(
            "Nouvelle conversation",
            key="btn_sidebar_new_chat",
            icon=":material/add:",
            type="primary",
            width="stretch",
        ):
            start_new_conversation()
            st.rerun()

        # Navigation Administration (strictement visible en mode Administrateur)
        if is_admin:
            st.markdown(
                '<div class="sidebar-admin-badge">Mode Administrateur</div>',
                unsafe_allow_html=True,
            )
            if st.button(
                "Consultant fiscal",
                key="nav_consultant",
                icon=":material/forum:",
                type="primary" if active_page == "consultant" else "secondary",
                width="stretch",
            ):
                if active_page != "consultant":
                    navigate_to("consultant")
                    st.rerun()
            if st.button(
                "Bibliothèque documentaire",
                key="nav_bibliotheque",
                icon=":material/menu_book:",
                type="primary" if active_page == "bibliotheque" else "secondary",
                width="stretch",
            ):
                if active_page != "bibliotheque":
                    navigate_to("bibliotheque")
                    st.rerun()

        # 3. Section Historique des conversations
        st.markdown(
            '<div class="sidebar-section-label">Historique des conversations</div>',
            unsafe_allow_html=True,
        )

        if not conversations:
            st.markdown(
                '<div class="sidebar-empty-history">Aucune conversation enregistrée.</div>',
                unsafe_allow_html=True,
            )
        else:
            for conv in conversations:
                cid = str(conv["id"])
                full_title = str(conv.get("title") or "Conversation")
                short_title = _truncate_title(full_title)
                is_selected = active_page == "consultant" and active_conv_id == cid

                col_open, col_menu = st.columns([4.4, 1.0], gap="small", vertical_alignment="center")
                with col_open:
                    if st.button(
                        short_title,
                        key=f"conv_open_{cid}",
                        icon=":material/chat_bubble_outline:",
                        type="primary" if is_selected else "secondary",
                        help=full_title,
                        width="stretch",
                    ):
                        select_conversation(cid)
                        st.rerun()

                with col_menu:
                    with st.popover(
                        "",
                        icon=":material/more_horiz:",
                        help="Renommer ou supprimer",
                    ):
                        with st.form(f"rename_form_{cid}", clear_on_submit=False, border=False):
                            new_name = st.text_input(
                                "Renommer",
                                value=full_title,
                                max_chars=80,
                                key=f"rename_input_{cid}",
                            )
                            if st.form_submit_button(
                                "Enregistrer le titre",
                                icon=":material/edit:",
                                width="stretch",
                            ):
                                if rename_conversation_state(cid, new_name):
                                    st.rerun()

                        st.markdown(
                            '<hr style="margin: 0.45rem 0; border: none; border-top: 1px solid #E2E8F0;"/>',
                            unsafe_allow_html=True,
                        )

                        if confirm_delete_id == cid:
                            st.caption("Confirmer la suppression définitive ?")
                            c_yes, c_no = st.columns(2)
                            with c_yes:
                                if st.button(
                                    "Supprimer",
                                    key=f"confirm_del_yes_{cid}",
                                    type="primary",
                                    width="stretch",
                                ):
                                    delete_conversation_state(cid)
                                    st.rerun()
                            with c_no:
                                if st.button(
                                    "Annuler",
                                    key=f"confirm_del_no_{cid}",
                                    width="stretch",
                                ):
                                    st.session_state.pop("confirm_delete_conv_id", None)
                                    st.rerun()
                        else:
                            if st.button(
                                "Supprimer",
                                key=f"ask_del_{cid}",
                                icon=":material/delete:",
                                width="stretch",
                            ):
                                st.session_state.confirm_delete_conv_id = cid
                                st.rerun()

        st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)

        # 4. Accès Administrateur conservé en bas de la barre latérale
        if is_admin:
            if st.button(
                "Se déconnecter",
                key="btn_admin_logout",
                icon=":material/logout:",
                type="secondary",
                width="stretch",
            ):
                logout_admin()
                st.rerun()
        else:
            with st.expander(
                "Accès Administrateur",
                expanded=False,
                icon=":material/lock:",
            ):
                if not get_configured_admin_password():
                    st.caption(
                        "Mot de passe non configuré (`FISCAL_AI_ADMIN_PASSWORD` dans `.env`)."
                    )
                else:
                    with st.form("admin_login_form", clear_on_submit=True):
                        pwd = st.text_input(
                            "Mot de passe",
                            type="password",
                            placeholder="Mot de passe admin",
                            key="sidebar_admin_password",
                        )
                        submitted = st.form_submit_button(
                            "Se connecter",
                            icon=":material/login:",
                            width="stretch",
                        )
                        if submitted:
                            if authenticate_admin(pwd):
                                st.rerun()
                            else:
                                st.error("Mot de passe incorrect.")
