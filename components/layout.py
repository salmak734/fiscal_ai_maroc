"""Mise en page minimale partagée par les deux espaces de Fiscal AI."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from data.demo.fiscal_data import DEMO_NOTICE

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def load_custom_css() -> None:
    """Injecte la feuille de style minimaliste dans Streamlit."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_minimal_header(
    title: str,
    subtitle: str,
    badge: str = "",
    badge_variant: str = "blue",
) -> None:
    """Affiche un en-tête épuré qui laisse un maximum d'espace au contenu."""
    allowed = {"navy", "blue", "soft", "amber", "green", "red"}
    css_variant = badge_variant if badge_variant in allowed else "blue"
    badge_html = (
        f'<span class="pill pill-{css_variant}">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div class="minimal-header">
            <div>
                <div class="minimal-title">{html.escape(title)}</div>
                <p class="minimal-subtitle">{html.escape(subtitle)}</p>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_demo_notice() -> None:
    """Affiche une mention discrète rappelant que le RAG n'est pas encore actif."""
    st.markdown(
        f'<div class="demo-inline-notice">{html.escape(DEMO_NOTICE)}</div>',
        unsafe_allow_html=True,
    )
