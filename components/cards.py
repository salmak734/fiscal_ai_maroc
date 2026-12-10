"""Éléments visuels réutilisables (badges et cartes de sources RAG)."""

from __future__ import annotations

import html

import streamlit as st


def render_pill(label: str, variant: str = "blue") -> str:
    """Retourne un badge HTML sécurisé."""
    allowed = {"navy", "blue", "soft", "amber", "green", "red"}
    css_variant = variant if variant in allowed else "blue"
    return f'<span class="pill pill-{css_variant}">{html.escape(label)}</span>'


def render_source_preview_card(source: dict) -> None:
    """Affiche une source structurée (document, article, page, passage)."""
    doc_name = html.escape(source.get("document_name", ""))
    article = render_pill(f"Article : {source.get('article', '—')}", "blue")
    page = render_pill(f"{source.get('page', 'Page —')}", "navy")
    excerpt = html.escape(source.get("excerpt", ""))

    st.markdown(
        f"""
        <div class="source-card">
            <div class="source-doc-name">{doc_name}</div>
            <div class="source-meta-row">{article}{page}</div>
            <p class="source-excerpt">{excerpt}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_rag_source_card(source: dict) -> None:
    """Affiche une source documentaire réelle récupérée depuis ChromaDB."""
    doc_name = html.escape(str(source.get("document_name") or "Document inconnu"))
    doc_type = str(source.get("document_type") or "").strip()
    year = source.get("year")
    legal_status = str(source.get("legal_status") or "En vigueur").strip()
    article = str(source.get("article") or "Non précisé").strip()
    page_label = str(source.get("page_label") or source.get("page_number") or "").strip()
    extraction_method = str(source.get("extraction_method") or "text").strip().lower()
    score = float(source.get("score") or 0.0)
    raw_excerpt = str(source.get("excerpt") or "").strip()
    if len(raw_excerpt) > 560:
        raw_excerpt = raw_excerpt[:560].rstrip() + "…"
    excerpt = html.escape(raw_excerpt)

    pills: list[str] = []
    if doc_type:
        pills.append(render_pill(doc_type, "soft"))
    if year:
        pills.append(render_pill(str(year), "navy"))

    status_variant = "green" if legal_status == "En vigueur" else "amber"
    pills.append(render_pill(legal_status, status_variant))

    if article and article != "Non précisé":
        pills.append(render_pill(article, "blue"))
    if page_label:
        prefix = "Pages" if "-" in page_label else "Page"
        pills.append(render_pill(f"{prefix} {page_label}", "navy"))

    method_label = "OCR" if extraction_method == "ocr" else "Texte"
    method_variant = "amber" if extraction_method == "ocr" else "soft"
    pills.append(render_pill(method_label, method_variant))

    pct = max(0, min(100, round(score * 100)))
    score_variant = "green" if pct >= 70 else "blue"
    pills.append(render_pill(f"Pertinence : {pct} %", score_variant))

    st.markdown(
        f"""
        <div class="source-card">
            <div class="source-doc-name">{doc_name}</div>
            <div class="source-meta-row">{"".join(pills)}</div>
            <p class="source-excerpt">{excerpt}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
