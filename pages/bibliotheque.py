"""Second espace : Bibliothèque documentaire (PDF + OCR + Indexation ChromaDB par lots)."""

from __future__ import annotations

import html

import streamlit as st

from components.cards import render_pill
from components.layout import render_minimal_header
from data.demo.fiscal_data import (
    DOCUMENT_CATEGORIES,
    DOCUMENT_TYPES,
    LEGAL_STATUSES,
    SOURCE_NATURES,
)
from services.document_service import (
    DEFAULT_LEGAL_STATUS,
    DEFAULT_SOURCE_NATURE,
    STATUS_IN_PROGRESS,
    VECTOR_STATUS_ERROR,
    VECTOR_STATUS_INDEXED,
    VECTOR_STATUS_IN_PROGRESS,
    add_pdf_document,
    delete_document,
    filter_documents,
    inspect_library_consistency,
    load_processed_content,
    reindex_all_documents,
    reprocess_document,
    resolve_document_path,
    sync_and_clean_orphans,
    update_document_classification,
)
from services.ocr_service import get_ocr_engine_status
from services.pdf_service import STATUS_ERROR, STATUS_OCR_REQUIRED, STATUS_PROCESSED
from services.state import is_admin_authenticated, refresh_documents
from services.vector_service import get_vector_store_status, search_passages

STATUS_FILTERS = [
    "Tous les statuts",
    STATUS_PROCESSED,
    STATUS_IN_PROGRESS,
    STATUS_OCR_REQUIRED,
    STATUS_ERROR,
]


def _render_status_badge(doc: dict) -> str:
    """Retourne le badge visuel correspondant au statut d'extraction/OCR."""
    status = doc.get("processing_status", STATUS_ERROR)
    if status == STATUS_IN_PROGRESS:
        return render_pill("En cours d'indexation", "amber")
    if status == STATUS_PROCESSED and doc.get("text_extracted"):
        ocr_pages = int(doc.get("ocr_pages_count", 0))
        text_pages = int(doc.get("text_pages_count", 0))
        if ocr_pages > 0 and text_pages > 0:
            return render_pill("Traité · Texte + OCR", "green")
        if ocr_pages > 0:
            return render_pill("Traité · OCR", "green")
        return render_pill("Traité · Texte extrait", "green")
    if status == STATUS_OCR_REQUIRED:
        return render_pill("OCR requis (PDF scanné)", "amber")
    return render_pill("Erreur de traitement", "red")


def _render_vector_badge(doc: dict) -> str:
    """Retourne le badge visuel correspondant au statut d'indexation ChromaDB."""
    v_status = doc.get("vector_status")
    if v_status == VECTOR_STATUS_IN_PROGRESS:
        return render_pill("Indexation en cours", "amber")
    if doc.get("vector_indexed") or v_status == VECTOR_STATUS_INDEXED:
        count = int(doc.get("indexed_chunks_count", doc.get("chunk_count", 0)))
        return render_pill(f"Indexé ChromaDB ({count})", "blue")
    if v_status == VECTOR_STATUS_ERROR:
        return render_pill("Erreur d'indexation", "red")
    return render_pill("Non indexé", "soft")


def _make_streamlit_progress(status_box, progress_bar, message_slot):
    """Construit un callback `progress_callback(current, total, message)` pour Streamlit."""

    def _callback(current: int, total: int, message: str) -> None:
        ratio = 0.0 if total <= 0 else max(0.0, min(1.0, current / total))
        progress_bar.progress(ratio, text=message)
        message_slot.caption(message)
        status_box.update(label=message, state="running")

    return _callback


def _render_extracted_preview(doc: dict) -> None:
    """Affiche les passages préparés pour le RAG et le texte extrait par page."""
    processed = load_processed_content(doc)
    if not processed:
        st.caption(
            "Données extraites indisponibles. Cliquez sur « Retraiter / Indexer » pour régénérer."
        )
        return

    chunks = processed.get("chunks", [])
    pages = processed.get("pages", [])

    tab_chunks, tab_pages = st.tabs(
        [
            f"Passages indexables ({len(chunks)})",
            f"Texte extrait par page ({len(pages)} page(s))",
        ]
    )

    with tab_chunks:
        if not chunks:
            st.info("Aucun passage préparé pour ce document.")
        else:
            max_display = min(len(chunks), 25)
            if len(chunks) > max_display:
                st.caption(
                    f"Affichage des {max_display} premiers passages sur {len(chunks)} préparés."
                )
            for chunk in chunks[:max_display]:
                page_pill = render_pill(f"Page {chunk['page_number']}", "navy")
                article_pill = render_pill(
                    f"Article : {chunk.get('article_hint', 'Non précisé')}", "blue"
                )
                method_pill = (
                    render_pill("OCR", "green")
                    if chunk.get("extraction_method") == "ocr"
                    else ""
                )
                size_pill = render_pill(f"{chunk.get('char_count', 0)} car.", "soft")
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-meta-row">
                            {page_pill}{article_pill}{method_pill}{size_pill}
                        </div>
                        <p class="source-excerpt">{html.escape(chunk.get("text", ""))}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_pages:
        if not pages:
            st.info("Aucune page extraite.")
        else:
            method_labels = {"text": "Texte", "ocr": "OCR", "none": "Sans texte"}
            page_labels = [
                f"Page {p['page_number']} "
                f"({method_labels.get(p.get('extraction_method', 'text'), 'Texte')} · "
                f"{p.get('char_count', 0)} caractères)"
                for p in pages
            ]
            selected_label = st.selectbox(
                "Sélectionner une page",
                options=page_labels,
                key=f"page_preview_{doc['id']}",
            )
            page_idx = page_labels.index(selected_label)
            page_data = pages[page_idx]
            page_text = page_data.get("text", "").strip()
            if page_text:
                st.text_area(
                    f"Contenu extrait — Page {page_data['page_number']}",
                    value=page_text,
                    height=220,
                    disabled=True,
                    key=f"page_text_{doc['id']}_{page_data['page_number']}",
                )
            else:
                st.warning(
                    f"La page {page_data['page_number']} ne contient pas de texte exploitable "
                    "(page vide ou image illisible)."
                )


def _render_semantic_search_tester(vector_available: bool, indexed_chunks: int) -> None:
    """Outil discret de vérification de la recherche sémantique et par article."""
    with st.expander(
        f"Tester la recherche documentaire ChromaDB ({indexed_chunks} passage(s) indexé(s))",
        expanded=False,
        icon=":material/search:",
    ):
        if not vector_available:
            st.warning(
                "ChromaDB n'est pas actif dans cet environnement. "
                "Lancez l'application avec `.venv312`."
            )
            return
        if indexed_chunks == 0:
            st.info("Importez d'abord au moins un PDF lisible pour tester la recherche.")
            return

        with st.form("vector_search_test_form", border=False):
            s1, s2, s3 = st.columns([2.2, 1.0, 0.8])
            with s1:
                search_query = st.text_input(
                    "Question fiscale ou numéro d'article",
                    placeholder="Ex : déduction de la TVA, Article 19, contrôle fiscal...",
                )
            with s2:
                search_cat = st.selectbox(
                    "Catégorie",
                    options=["Toutes les catégories", *DOCUMENT_CATEGORIES],
                )
            with s3:
                top_k = st.number_input("Résultats", min_value=1, max_value=10, value=3, step=1)

            run_search = st.form_submit_button(
                "Rechercher les passages pertinents",
                type="primary",
                icon=":material/manage_search:",
            )

        if run_search:
            if not search_query.strip():
                st.warning("Saisissez une question fiscale ou un numéro d'article.")
            else:
                with st.spinner("Recherche sémantique en cours..."):
                    hits = search_passages(
                        query=search_query,
                        top_k=int(top_k),
                        category=search_cat,
                    )
                if not hits:
                    st.info("Aucun passage correspondant trouvé dans la base indexée.")
                else:
                    st.caption(f"{len(hits)} passage(s) pertinent(s) trouvé(s) dans ChromaDB :")
                    for hit in hits:
                        score_pct = int(round(float(hit.get("score", 0.0)) * 100))
                        doc_name = html.escape(str(hit.get("document_name", "")))
                        badges = "".join(
                            [
                                render_pill(f"Pertinence : {score_pct}%", "green"),
                                render_pill(f"Page {hit.get('page_number', '?')}", "navy"),
                                render_pill(
                                    f"Article : {hit.get('article_hint', 'Non précisé')}", "blue"
                                ),
                                render_pill(str(hit.get("category", "")), "soft"),
                                render_pill(str(hit.get("year", "")), "soft"),
                                render_pill(
                                    "OCR" if hit.get("extraction_method") == "ocr" else "Texte",
                                    "soft",
                                ),
                            ]
                        )
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <div class="source-doc-name">{doc_name}</div>
                                <div class="source-meta-row">{badges}</div>
                                <p class="source-excerpt">{html.escape(str(hit.get("text", "")))}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


def _run_sync_with_progress(reintegrate_orphans: bool, remove_orphans: bool = False) -> None:
    """Exécute `sync_and_clean_orphans()` avec barre de progression visuelle."""
    with st.status("Vérification et synchronisation de la base…", expanded=True) as status_box:
        pbar = st.progress(0.0, text="Initialisation…")
        msg_slot = st.empty()
        cb = _make_streamlit_progress(status_box, pbar, msg_slot)
        report = sync_and_clean_orphans(
            reintegrate_orphan_pdfs=reintegrate_orphans,
            remove_orphan_pdfs=remove_orphans,
            batch_size=50,
            progress_callback=cb,
        )
        status_box.update(label="Synchronisation terminée.", state="complete", expanded=False)

    refresh_documents()
    parts = [
        f"Catalogue : {report['catalog_chunks_sum']} passage(s) · "
        f"ChromaDB : {report['chroma_chunks_count']} passage(s)",
    ]
    if report["orphan_vectors_removed"]:
        parts.append(f"{report['orphan_vectors_removed']} vecteur(s) orphelin(s) nettoyé(s)")
    if report["reintegrated_docs"]:
        names = ", ".join(item["name"] for item in report["reintegrated_docs"])
        parts.append(f"{len(report['reintegrated_docs'])} PDF réintégré(s) ({names})")
    if report["removed_orphan_pdfs"]:
        parts.append(f"{len(report['removed_orphan_pdfs'])} PDF orphelin(s) supprimé(s)")
    if report["repaired_docs"]:
        parts.append(f"{len(report['repaired_docs'])} document(s) réparé(s)")

    level = "success" if report["is_consistent"] else "warning"
    prefix = "Base synchronisée (0 orphelin)" if report["is_consistent"] else "Synchronisation partielle"
    st.session_state.library_feedback = (level, f"{prefix} — " + " · ".join(parts) + ".")
    st.rerun()


def render() -> None:
    """Affiche la base documentaire PDF persistante (strictement réservée à l'Administrateur)."""
    if not is_admin_authenticated():
        st.session_state.active_page = "consultant"
        st.warning(
            "Accès restreint : la Bibliothèque documentaire est réservée à l'Administrateur. "
            "Veuillez vous connecter via « Accès Administrateur » dans la barre latérale.",
            icon=":material/lock:",
        )
        from pages.consultant import render as render_consultant

        render_consultant()
        return

    documents = refresh_documents()
    indexed_docs_count = sum(1 for d in documents if d.get("vector_indexed"))
    ocr_status = get_ocr_engine_status()
    vector_status = get_vector_store_status()
    consistency = inspect_library_consistency()

    render_minimal_header(
        title="Bibliothèque documentaire",
        subtitle=(
            "Importez vos PDF fiscaux : extraction page par page, OCR automatique (FR/EN) "
            "et indexation sémantique par lots dans ChromaDB."
        ),
        badge=f"{len(documents)} PDF · {indexed_docs_count} indexé(s) ChromaDB",
    )

    feedback = st.session_state.pop("library_feedback", None)
    if feedback:
        level, msg = feedback
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    # Alerte discrète uniquement si une incohérence (orphelins / décalage ChromaDB) est détectée
    if not consistency["is_consistent"] and vector_status.available:
        details: list[str] = []
        if consistency["orphan_pdfs"]:
            details.append(
                f"{len(consistency['orphan_pdfs'])} PDF orphelin(s) dans `data/uploads/` "
                f"({', '.join(consistency['orphan_pdfs'])})"
            )
        if consistency["orphan_chunks_count"] > 0:
            details.append(
                f"{consistency['orphan_chunks_count']} passage(s) orphelin(s) dans ChromaDB"
            )
        if consistency["catalog_chunks_sum"] != consistency["chroma_chunks_count"]:
            details.append(
                f"décalage catalogue ({consistency['catalog_chunks_sum']}) / "
                f"ChromaDB ({consistency['chroma_chunks_count']})"
            )
        if consistency["in_progress_docs"]:
            details.append(f"{len(consistency['in_progress_docs'])} import(s) interrompu(s)")

        st.warning("Incohérence détectée : " + " · ".join(details) + ".")
        if consistency["orphan_pdfs"]:
            a1, a2 = st.columns(2)
            with a1:
                if st.button(
                    "Réintégrer les PDF orphelins et synchroniser",
                    key="btn_reintegrate_orphans",
                    type="primary",
                    icon=":material/restore_page:",
                    width="stretch",
                ):
                    _run_sync_with_progress(reintegrate_orphans=True, remove_orphans=False)
            with a2:
                if st.button(
                    "Supprimer les orphelins et nettoyer ChromaDB",
                    key="btn_purge_orphans",
                    icon=":material/cleaning_services:",
                    width="stretch",
                ):
                    _run_sync_with_progress(reintegrate_orphans=False, remove_orphans=True)

    # 1. Zone d'import d'un document PDF
    with st.form("upload_pdf_form", clear_on_submit=True, border=True):
        st.markdown("**Ajouter un document PDF à la base de connaissances**")
        uploaded_pdf = st.file_uploader(
            "Sélectionnez un fichier PDF fiscal",
            type=["pdf"],
            accept_multiple_files=False,
            help=(
                "Le PDF reçoit un identifiant unique réservé avant écriture, est extrait "
                "(avec OCR si scanné), découpé et indexé par lots de 50 passages dans ChromaDB."
            ),
        )

        c1, c2, c3 = st.columns([1.3, 1.3, 0.8])
        with c1:
            doc_type = st.selectbox("Type de document", options=DOCUMENT_TYPES)
        with c2:
            category = st.selectbox("Classement / Catégorie", options=DOCUMENT_CATEGORIES)
        with c3:
            year = st.number_input(
                "Année",
                min_value=2000,
                max_value=2035,
                value=2026,
                step=1,
            )

        m1, m2 = st.columns(2)
        with m1:
            source_nature = st.selectbox(
                "Nature de la source",
                options=SOURCE_NATURES,
                index=0,
            )
        with m2:
            legal_status = st.selectbox(
                "Statut juridique",
                options=LEGAL_STATUSES,
                index=0,
            )

        status_parts = []
        if ocr_status.available:
            status_parts.append(f"OCR : {ocr_status.engine_label}")
        if vector_status.available:
            status_parts.append(
                f"Index : {vector_status.engine_label} ({vector_status.model_name})"
            )
        if status_parts:
            st.caption(" · ".join(status_parts))
        if not vector_status.available:
            st.warning(vector_status.detail)

        submitted = st.form_submit_button(
            "Importer, traiter et indexer le PDF",
            type="primary",
            icon=":material/upload_file:",
        )
        if submitted:
            if uploaded_pdf is None:
                st.warning("Veuillez sélectionner un fichier PDF avant d'importer.")
            else:
                with st.status(
                    f"Import et indexation de « {uploaded_pdf.name} »…",
                    expanded=True,
                ) as status_box:
                    pbar = st.progress(0.0, text="Démarrage…")
                    msg_slot = st.empty()
                    cb = _make_streamlit_progress(status_box, pbar, msg_slot)
                    created = add_pdf_document(
                        uploaded_file=uploaded_pdf,
                        doc_type=doc_type,
                        category=category,
                        year=int(year),
                        source_nature=source_nature,
                        legal_status=legal_status,
                        batch_size=50,
                        progress_callback=cb,
                    )
                    status_box.update(label="Traitement terminé.", state="complete", expanded=False)

                refresh_documents()

                if created["processing_status"] == STATUS_PROCESSED:
                    ocr_suffix = (
                        f" (dont {created['ocr_pages_count']} page(s) via OCR)"
                        if created.get("ocr_applied")
                        else ""
                    )
                    if created.get("vector_indexed"):
                        st.session_state.library_feedback = (
                            "success",
                            f"« {created['name']} » traité et indexé dans ChromaDB : "
                            f"{created['extracted_pages_count']}/{created['page_count']} page(s) "
                            f"extraites{ocr_suffix}, {created['indexed_chunks_count']} passage(s) indexés.",
                        )
                    else:
                        st.session_state.library_feedback = (
                            "warning",
                            f"« {created['name']} » extrait ({created['chunk_count']} passages), "
                            f"mais non indexé dans ChromaDB : {created.get('vector_error', 'Erreur inconnue.')}",
                        )
                elif created["processing_status"] == STATUS_OCR_REQUIRED:
                    st.session_state.library_feedback = (
                        "warning",
                        f"« {created['name']} » enregistré, mais aucun texte exploitable n'a pu être "
                        f"reconnu (non indexé). {created.get('error_message', 'OCR requis.')}",
                    )
                else:
                    st.session_state.library_feedback = (
                        "error",
                        f"« {created['name']} » enregistré avec une erreur de traitement : "
                        f"{created.get('error_message', 'Lecture impossible.')}",
                    )
                st.rerun()

    # 2. Test discret de recherche documentaire ChromaDB (replié par défaut)
    _render_semantic_search_tester(
        vector_available=vector_status.available,
        indexed_chunks=vector_status.total_chunks,
    )

    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)

    # 3. Filtres discrets
    f1, f2, f3, f4 = st.columns([1.4, 1.15, 1.15, 0.95])
    with f1:
        query = st.text_input(
            "Filtrer par nom",
            placeholder="Rechercher un document PDF...",
            key="lib_search_query",
        )
    with f2:
        selected_category = st.selectbox(
            "Catégorie",
            options=["Toutes les catégories", *DOCUMENT_CATEGORIES],
            key="lib_filter_category",
        )
    with f3:
        selected_type = st.selectbox(
            "Type",
            options=["Tous les types", *DOCUMENT_TYPES],
            key="lib_filter_type",
        )
    with f4:
        selected_status = st.selectbox(
            "Statut",
            options=STATUS_FILTERS,
            key="lib_filter_status",
        )

    filtered = filter_documents(
        documents=documents,
        query=query,
        category=selected_category,
        doc_type=selected_type,
        status=selected_status,
    )

    # Barre d'information + actions de maintenance (Synchroniser + Réindexer)
    info_col, sync_col, reindex_col = st.columns([2.2, 1.35, 1.1], vertical_alignment="center")
    with info_col:
        st.caption(
            f"{len(filtered)} document(s) affiché(s) sur {len(documents)} · "
            f"{consistency['catalog_chunks_sum']} passage(s) catalogue / "
            f"{vector_status.total_chunks} dans ChromaDB."
        )
    with sync_col:
        if st.button(
            "Vérifier / Synchroniser la base",
            key="btn_sync_library",
            icon=":material/fact_check:",
            disabled=not vector_status.available,
            width="stretch",
        ):
            _run_sync_with_progress(reintegrate_orphans=True, remove_orphans=False)
    with reindex_col:
        if st.button(
            "Réindexer la base",
            key="btn_reindex_all",
            icon=":material/sync:",
            disabled=not vector_status.available or len(documents) == 0,
            width="stretch",
        ):
            with st.status("Réindexation complète par lots de ChromaDB…", expanded=True) as status_box:
                pbar = st.progress(0.0, text="Initialisation…")
                msg_slot = st.empty()
                cb = _make_streamlit_progress(status_box, pbar, msg_slot)
                summary = reindex_all_documents(batch_size=50, progress_callback=cb)
                status_box.update(label="Réindexation terminée.", state="complete", expanded=False)

            refresh_documents()
            if summary["success"]:
                st.session_state.library_feedback = (
                    "success",
                    f"Réindexation complète réussie : {summary['indexed_docs']}/{summary['eligible_docs']} "
                    f"document(s) éligible(s), {summary['indexed_chunks']} passage(s) indexé(s) sans doublon.",
                )
            else:
                st.session_state.library_feedback = (
                    "warning",
                    summary.get("error") or "La réindexation complète a rencontré une erreur.",
                )
            st.rerun()

    if not documents:
        st.info(
            "Votre bibliothèque est vide pour le moment. Importez un premier document PDF "
            "(classique ou scanné) ci-dessus : il sera extrait, conservé et indexé dans ChromaDB."
        )
        return

    if not filtered:
        st.info("Aucun document ne correspond à vos filtres actuels.")
        return

    # 4. Liste des documents persistés
    for doc in filtered:
        status_pill = _render_status_badge(doc)
        vector_pill = _render_vector_badge(doc)
        type_pill = render_pill(doc.get("type", "PDF"), "navy")
        cat_pill = render_pill(doc.get("category", "Fiscalité générale"), "soft")
        doc_nature = doc.get("source_nature", DEFAULT_SOURCE_NATURE)
        doc_legal = doc.get("legal_status", DEFAULT_LEGAL_STATUS)
        legal_pill = render_pill(
            doc_legal, "green" if doc_legal == "En vigueur" else "amber"
        )
        nature_pill = render_pill(doc_nature, "soft")

        text_ok_label = (
            "Texte extrait avec succès"
            if doc.get("text_extracted")
            else "Texte non extrait"
        )
        ocr_pages_count = int(doc.get("ocr_pages_count", 0))
        ocr_detail = f" dont {ocr_pages_count} via OCR" if ocr_pages_count > 0 else ""
        pages_info = (
            f"{doc.get('extracted_pages_count', 0)}/{doc.get('page_count', 0)} page(s){ocr_detail} · "
            f"{doc.get('chunk_count', 0)} passage(s)"
            if doc.get("page_count", 0) > 0
            else "0 page extraite"
        )

        with st.container(border=True):
            col_info, col_actions = st.columns([2.2, 1.2], vertical_alignment="top")

            with col_info:
                error_block = ""
                err_msg = doc.get("error_message")
                if err_msg:
                    box_cls = (
                        "doc-ocr-box"
                        if doc.get("processing_status") == STATUS_OCR_REQUIRED
                        else "doc-error-box"
                    )
                    error_block = f'<div class="{box_cls}">{html.escape(err_msg)}</div>'

                vector_err_block = ""
                if doc.get("vector_error"):
                    vector_err_block = (
                        f'<div class="doc-error-box">'
                        f'Indexation ChromaDB : {html.escape(doc["vector_error"])}</div>'
                    )

                note_block = ""
                if doc.get("processing_note"):
                    note_block = (
                        f'<div class="doc-note-line">{html.escape(doc["processing_note"])}</div>'
                    )

                st.markdown(
                    f"""
                    <div class="doc-row-title">{html.escape(doc["name"])}</div>
                    <div style="display:flex; flex-wrap:wrap; gap:0.35rem; margin-bottom:0.35rem;">
                        {status_pill}{vector_pill}{legal_pill}{nature_pill}{type_pill}{cat_pill}
                    </div>
                    <div class="doc-row-meta">
                        <strong>ID :</strong> {html.escape(doc["id"])} ·
                        <strong>Année :</strong> {doc["year"]} ·
                        <strong>Ajouté le :</strong> {html.escape(doc["added_at"])} ·
                        <strong>Taille :</strong> {html.escape(doc.get("size_label", "—"))}<br/>
                        <strong>Extraction :</strong> {text_ok_label} ({pages_info})
                    </div>
                    {error_block}
                    {vector_err_block}
                    {note_block}
                    """,
                    unsafe_allow_html=True,
                )

            with col_actions:
                current_cat = doc.get("category", DOCUMENT_CATEGORIES[0])
                cat_index = (
                    DOCUMENT_CATEGORIES.index(current_cat)
                    if current_cat in DOCUMENT_CATEGORIES
                    else 0
                )
                chosen_cat = st.selectbox(
                    "Classer dans",
                    options=DOCUMENT_CATEGORIES,
                    index=cat_index,
                    key=f"reclass_{doc['id']}",
                )

                meta_c1, meta_c2 = st.columns(2)
                with meta_c1:
                    legal_idx = (
                        LEGAL_STATUSES.index(doc_legal)
                        if doc_legal in LEGAL_STATUSES
                        else 0
                    )
                    chosen_legal = st.selectbox(
                        "Statut",
                        options=LEGAL_STATUSES,
                        index=legal_idx,
                        key=f"legal_{doc['id']}",
                    )
                with meta_c2:
                    nature_idx = (
                        SOURCE_NATURES.index(doc_nature)
                        if doc_nature in SOURCE_NATURES
                        else 0
                    )
                    chosen_nature = st.selectbox(
                        "Nature",
                        options=SOURCE_NATURES,
                        index=nature_idx,
                        key=f"nature_{doc['id']}",
                    )

                if (
                    chosen_cat != current_cat
                    or chosen_legal != doc_legal
                    or chosen_nature != doc_nature
                ):
                    update_document_classification(
                        doc_id=doc["id"],
                        category=chosen_cat,
                        source_nature=chosen_nature,
                        legal_status=chosen_legal,
                    )
                    refresh_documents()
                    st.rerun()

                pdf_path = resolve_document_path(doc.get("file_path"))
                btn_cols = st.columns(2)
                with btn_cols[0]:
                    if pdf_path and pdf_path.exists():
                        st.download_button(
                            "Ouvrir PDF",
                            data=pdf_path.read_bytes(),
                            file_name=doc["name"],
                            mime="application/pdf",
                            icon=":material/download:",
                            key=f"dl_{doc['id']}",
                            width="stretch",
                        )
                    else:
                        st.button(
                            "PDF absent",
                            key=f"missing_{doc['id']}",
                            disabled=True,
                            width="stretch",
                        )
                with btn_cols[1]:
                    if st.button(
                        "Supprimer",
                        key=f"del_{doc['id']}",
                        icon=":material/delete:",
                        width="stretch",
                    ):
                        delete_document(doc["id"])
                        refresh_documents()
                        st.rerun()

                if not doc.get("text_extracted") or not doc.get("vector_indexed"):
                    if st.button(
                        "Retraiter / Indexer",
                        key=f"reproc_{doc['id']}",
                        icon=":material/refresh:",
                        width="stretch",
                    ):
                        with st.status(
                            f"Retraitement de « {doc['name']} »…", expanded=True
                        ) as status_box:
                            pbar = st.progress(0.0, text="Initialisation…")
                            msg_slot = st.empty()
                            cb = _make_streamlit_progress(status_box, pbar, msg_slot)
                            reprocess_document(doc["id"], batch_size=50, progress_callback=cb)
                            status_box.update(label="Terminé.", state="complete", expanded=False)
                        refresh_documents()
                        st.rerun()

            if doc.get("text_extracted"):
                with st.expander(
                    f"Consulter le contenu extrait et les passages ({doc.get('chunk_count', 0)})",
                    expanded=False,
                    icon=":material/article:",
                ):
                    _render_extracted_preview(doc)
