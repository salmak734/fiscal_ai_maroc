"""Service de base vectorielle ChromaDB persistante pour Fiscal AI.

Responsabilités :
- Stocker localement les passages vectorisés dans `data/library/chroma_db/`.
- Indexer uniquement les documents exploitables (`rag_ready = True`).
- Préserver toutes les métadonnées : document, type, catégorie, année, page,
  article détecté, numéro d'article normalisé et méthode d'extraction (text/ocr).
- Empêcher tout doublon lors d'une nouvelle indexation (suppression préalable
  par `document_id` + identifiants déterministes `chunk_id`).
- Mettre à jour ou supprimer les passages lorsqu'un document est reclassé,
  retraité ou supprimé.
- Fournir une recherche sémantique fiable + détection directe de numéro d'article
  (français, arabe, anglais) et une réindexation complète.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import importlib.util
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata

from services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    embed_passages,
    embed_query,
    is_embedding_backend_available,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "data" / "library" / "chroma_db"
COLLECTION_NAME = "fiscal_ai_passages"
DEFAULT_UPSERT_BATCH_SIZE = 50

_ARTICLE_QUERY_RE = re.compile(
    r"(?:\b(?:article|art\.?)\s*|المادة\s+)(\d+(?:\s*(?:bis|ter|quater|[A-Z]))?)\b",
    re.IGNORECASE,
)

_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou",
    "en", "au", "aux", "sur", "pour", "par", "dans", "avec", "sans", "sous",
    "est", "sont", "qui", "que", "quoi", "quel", "quelle", "quels", "quelles",
    "comment", "combien", "peut", "faut", "il", "elle", "on", "se", "ce", "cette",
    "the", "and", "for", "with", "from", "that", "this", "what", "how", "are",
    "في", "من", "على", "إلى", "عن", "مع", "ما", "هو", "هي", "التي", "الذي",
}


def _strip_accents(text: str) -> str:
    """Supprime les accents latins pour une comparaison lexicale robuste."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _extract_query_terms(text: str) -> list[str]:
    """Extrait les termes significatifs (FR/EN/AR) d'une requête."""
    normalized = _strip_accents(text.lower())
    raw_tokens = re.findall(r"[a-z0-9\u0600-\u06ff]{2,}", normalized)
    return [tok for tok in raw_tokens if tok not in _STOPWORDS]


def _compute_lexical_score(query_terms: list[str], doc_text: str) -> float:
    """Calcule un score lexical normalisé [0, 1] insensible aux accents (supporte préfixes)."""
    if not query_terms or not doc_text:
        return 0.0
    doc_norm = _strip_accents(doc_text.lower())
    doc_tokens = set(re.findall(r"[a-z0-9\u0600-\u06ff]{2,}", doc_norm))
    if not doc_tokens:
        return 0.0

    matched = 0.0
    for term in query_terms:
        if term in doc_tokens:
            matched += 1.0
        elif len(term) >= 5:
            stem = term[:5]
            if any(dt.startswith(stem) for dt in doc_tokens):
                matched += 0.75
    return min(1.0, matched / len(query_terms))

_CLIENT_CACHE: dict[str, Any] = {}
_COLLECTION_CACHE: dict[str, Any] = {}
_ST_CACHED_CLIENT_LOADER: Any = None
_ST_CACHED_COLLECTION_LOADER: Any = None


def _is_streamlit_runtime() -> bool:
    """Retourne True uniquement lorsque le code s'exécute dans une session Streamlit active."""
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def _create_persistent_client(persist_dir_str: str):
    """Initialise un PersistentClient ChromaDB pour le chemin fourni."""
    if not is_chromadb_installed():
        raise RuntimeError(
            "Le module `chromadb` n'est pas installé dans cet environnement. "
            "Lancez l'application avec `.venv312` (Python 3.12)."
        )

    import chromadb

    target = Path(persist_dir_str)
    target.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target))


def _get_streamlit_cached_client_loader():
    """Construit paresseusement le chargeur ChromaDB décoré `@st.cache_resource`."""
    global _ST_CACHED_CLIENT_LOADER
    if _ST_CACHED_CLIENT_LOADER is None:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _cached_client(persist_dir_str: str):
            return _create_persistent_client(persist_dir_str)

        _ST_CACHED_CLIENT_LOADER = _cached_client
    return _ST_CACHED_CLIENT_LOADER


def _get_streamlit_cached_collection_loader():
    """Construit le chargeur de collection ChromaDB décoré `@st.cache_resource`."""
    global _ST_CACHED_COLLECTION_LOADER
    if _ST_CACHED_COLLECTION_LOADER is None:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _cached_collection(persist_dir_str: str, collection_name: str):
            client = _get_streamlit_cached_client_loader()(persist_dir_str)
            return client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_model": DEFAULT_EMBEDDING_MODEL,
                },
            )

        _ST_CACHED_COLLECTION_LOADER = _cached_collection
    return _ST_CACHED_COLLECTION_LOADER


@dataclass
class VectorStoreStatus:
    """État global de la base vectorielle ChromaDB."""

    available: bool
    engine_label: str
    model_name: str
    persist_dir: str
    total_chunks: int = 0
    detail: str = ""


@dataclass
class IndexResult:
    """Résultat d'une opération d'indexation documentaire dans ChromaDB."""

    success: bool
    indexed_count: int = 0
    indexed_at: str | None = None
    error_message: str | None = None


def is_chromadb_installed() -> bool:
    """Vérifie sans exception si `chromadb` est disponible dans cet environnement."""
    return importlib.util.find_spec("chromadb") is not None


def _normalize_article_number(raw: str | None) -> str:
    """Extrait la clé normalisée d'un numéro d'article (ex. 'Article 19 bis' -> '19 bis')."""
    if not raw:
        return ""
    match = _ARTICLE_QUERY_RE.search(raw)
    if match:
        return re.sub(r"\s+", " ", match.group(1).strip()).lower()
    # Si l'utilisateur a saisi directement un numéro (ex. "19" ou "101 bis")
    direct = re.fullmatch(r"\s*(\d+(?:\s*(?:bis|ter|quater|[A-Z]))?)\s*", raw, re.IGNORECASE)
    if direct:
        return re.sub(r"\s+", " ", direct.group(1).strip()).lower()
    return ""


_ARTICLE_PLURAL_RE = re.compile(
    r"\b(?:articles|art\.?)\s+(\d+)\s*(?:et|à|-|–|and|to)\s*(\d+)\b",
    re.IGNORECASE,
)


def _is_article_heading_chunk(doc_text: str, art_num: str) -> bool:
    """Retourne True si le passage contient un véritable en-tête/définition de l'article."""
    if not doc_text or not art_num:
        return False
    escaped = re.escape(art_num.strip()).replace(r"\ ", r"\s+")
    pattern = re.compile(
        rf"(?:^|\n|\s{{2,}})(?:Article|Art\.?)\s+{escaped}\s*(?:\.-|\.\s*-|:|-|–|—|\n)",
        re.IGNORECASE,
    )
    return bool(pattern.search(doc_text[:450]))


def _is_toc_chunk(doc_text: str) -> bool:
    """Détecte une page de sommaire / table des matières (lignes de points de conduite)."""
    if not doc_text:
        return False
    return len(re.findall(r"\.{6,}", doc_text)) >= 2


def _is_footnote_only_chunk(doc_text: str) -> bool:
    """Détecte un passage composé quasi exclusivement de notes de bas de page LF."""
    cleaned = (doc_text or "").strip()
    if not cleaned or len(cleaned) > 460:
        return False
    lf_refs = re.findall(
        r"Article\s+\d+\s+de\s+la\s+loi\s+de\s+finances\s+n[°o]",
        cleaned,
        re.IGNORECASE,
    )
    if not lf_refs:
        return False
    # Si le bloc ne contient presque que des références de notes de bas de page
    stripped = re.sub(
        r"(?:\b\d{1,3}\b|Articles?\s+[\d,\set]+des?\s+lois?\s+de\s+finances[^\n]*|Article\s+\d+\s+de\s+la\s+loi\s+de\s+finances[^\n]*)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    meaningful = re.sub(r"[\W\d_]+", "", stripped)
    return len(meaningful) < 40


def _extract_all_article_numbers(raw: str | None) -> list[str]:
    """Extrait tous les numéros d'articles distincts mentionnés dans une question."""
    if not raw:
        return []
    found: list[str] = []
    for match in _ARTICLE_PLURAL_RE.finditer(raw):
        a, b = match.group(1), match.group(2)
        for num in (a, b):
            if num not in found:
                found.append(num)
    for match in _ARTICLE_QUERY_RE.finditer(raw):
        norm = re.sub(r"\s+", " ", match.group(1).strip()).lower()
        if norm and norm not in found:
            found.append(norm)
    if not found:
        single = _normalize_article_number(raw)
        if single:
            found.append(single)
    return found


def _get_client(persist_dir: Path = CHROMA_DIR):
    """Retourne un PersistentClient ChromaDB mis en cache (`@st.cache_resource` ou singleton)."""
    key = str(persist_dir.resolve())
    if _is_streamlit_runtime():
        loader = _get_streamlit_cached_client_loader()
        client = loader(key)
        _CLIENT_CACHE[key] = client
        return client

    if key in _CLIENT_CACHE:
        return _CLIENT_CACHE[key]

    client = _create_persistent_client(key)
    _CLIENT_CACHE[key] = client
    return client


def _get_collection(persist_dir: Path = CHROMA_DIR):
    """Ouvre ou crée la collection ChromaDB en cache (`@st.cache_resource` ou singleton)."""
    key = str(persist_dir.resolve())
    if _is_streamlit_runtime():
        loader = _get_streamlit_cached_collection_loader()
        collection = loader(key, COLLECTION_NAME)
        _COLLECTION_CACHE[key] = collection
        return collection

    if key in _COLLECTION_CACHE:
        return _COLLECTION_CACHE[key]

    client = _get_client(persist_dir)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
        },
    )
    _COLLECTION_CACHE[key] = collection
    return collection


def warmup_vector_store(persist_dir: Path = CHROMA_DIR) -> int:
    """Précharge le client et la collection ChromaDB en cache dès le démarrage."""
    if not is_chromadb_installed():
        return 0
    collection = _get_collection(persist_dir)
    return int(collection.count())


def reset_client_cache() -> None:
    """Vide les caches mémoire client/collection (singleton + `@st.cache_resource`)."""
    _COLLECTION_CACHE.clear()
    _CLIENT_CACHE.clear()
    if _ST_CACHED_COLLECTION_LOADER is not None and hasattr(_ST_CACHED_COLLECTION_LOADER, "clear"):
        _ST_CACHED_COLLECTION_LOADER.clear()
    if _ST_CACHED_CLIENT_LOADER is not None and hasattr(_ST_CACHED_CLIENT_LOADER, "clear"):
        _ST_CACHED_CLIENT_LOADER.clear()


def get_vector_store_status(persist_dir: Path = CHROMA_DIR) -> VectorStoreStatus:
    """Retourne l'état actuel de ChromaDB et du moteur d'embeddings."""
    if not is_chromadb_installed() or not is_embedding_backend_available():
        missing = []
        if not is_chromadb_installed():
            missing.append("chromadb")
        if not is_embedding_backend_available():
            missing.append("fastembed (ou sentence-transformers)")
        return VectorStoreStatus(
            available=False,
            engine_label="ChromaDB indisponible",
            model_name=DEFAULT_EMBEDDING_MODEL,
            persist_dir=str(persist_dir),
            total_chunks=0,
            detail=(
                f"Dépendance(s) manquante(s) dans cet environnement : {', '.join(missing)}. "
                "Utilisez l'environnement `.venv312` (Python 3.12)."
            ),
        )

    try:
        collection = _get_collection(persist_dir)
        count = int(collection.count())
        return VectorStoreStatus(
            available=True,
            engine_label="ChromaDB (local persistant)",
            model_name=DEFAULT_EMBEDDING_MODEL,
            persist_dir=str(persist_dir),
            total_chunks=count,
            detail=f"ChromaDB prêt · {count} passage(s) indexé(s) · modèle {DEFAULT_EMBEDDING_MODEL}.",
        )
    except Exception as exc:
        return VectorStoreStatus(
            available=False,
            engine_label="ChromaDB (erreur)",
            model_name=DEFAULT_EMBEDDING_MODEL,
            persist_dir=str(persist_dir),
            total_chunks=0,
            detail=f"Erreur d'initialisation ChromaDB : {exc}",
        )


def delete_document_chunks(doc_id: str, persist_dir: Path = CHROMA_DIR) -> bool:
    """Supprime tous les passages vectorisés associés à un document."""
    if not is_chromadb_installed():
        return False
    try:
        collection = _get_collection(persist_dir)
        collection.delete(where={"document_id": doc_id})
        return True
    except Exception:
        return False


def count_document_chunks(doc_id: str, persist_dir: Path = CHROMA_DIR) -> int:
    """Compte le nombre exact de passages actuellement présents dans ChromaDB pour un document."""
    if not is_chromadb_installed():
        return 0
    try:
        collection = _get_collection(persist_dir)
        existing = collection.get(where={"document_id": doc_id}, include=[])
        return len(existing.get("ids") or [])
    except Exception:
        return 0


def clean_orphan_chunks(
    valid_docs: dict[str, str],
    persist_dir: Path = CHROMA_DIR,
) -> dict:
    """Supprime de ChromaDB tout passage orphelin (document_id inconnu ou nom incohérent).

    `valid_docs` associe chaque `document_id` éligible (`rag_ready=True`) à son
    `document_name` officiel dans `catalog.json`.
    """
    if not is_chromadb_installed():
        return {
            "success": False,
            "checked": 0,
            "removed_chunks": 0,
            "remaining_chunks": 0,
            "orphan_groups": {},
            "error": "ChromaDB indisponible dans cet environnement.",
        }

    try:
        collection = _get_collection(persist_dir)
        data = collection.get(include=["metadatas"])
        all_ids = data.get("ids") or []
        all_metas = data.get("metadatas") or []

        orphan_ids: list[str] = []
        orphan_groups: dict[str, int] = {}

        for cid, meta in zip(all_ids, all_metas):
            meta_dict = meta or {}
            doc_id = str(meta_dict.get("document_id") or "")
            doc_name = str(meta_dict.get("document_name") or "")
            expected_name = valid_docs.get(doc_id)

            if expected_name is None or (doc_name and doc_name != expected_name):
                orphan_ids.append(cid)
                group_key = f"{doc_id or 'SANS_ID'} · {doc_name or 'inconnu'}"
                orphan_groups[group_key] = orphan_groups.get(group_key, 0) + 1

        # Suppression par lots pour rester rapide et fiable sur de gros volumes
        delete_batch_size = 500
        for start in range(0, len(orphan_ids), delete_batch_size):
            collection.delete(ids=orphan_ids[start : start + delete_batch_size])

        remaining = int(collection.count())
        return {
            "success": True,
            "checked": len(all_ids),
            "removed_chunks": len(orphan_ids),
            "remaining_chunks": remaining,
            "orphan_groups": orphan_groups,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "checked": 0,
            "removed_chunks": 0,
            "remaining_chunks": 0,
            "orphan_groups": {},
            "error": f"Erreur lors du nettoyage ChromaDB : {exc}",
        }


def inspect_orphan_chunks(
    valid_docs: dict[str, str],
    persist_dir: Path = CHROMA_DIR,
) -> dict:
    """Diagnostique en lecture seule les passages orphelins présents dans ChromaDB."""
    if not is_chromadb_installed():
        return {"available": False, "total_chunks": 0, "orphan_chunks": 0, "orphan_groups": {}}
    try:
        collection = _get_collection(persist_dir)
        data = collection.get(include=["metadatas"])
        all_ids = data.get("ids") or []
        all_metas = data.get("metadatas") or []

        orphan_count = 0
        orphan_groups: dict[str, int] = {}
        for meta in all_metas:
            meta_dict = meta or {}
            doc_id = str(meta_dict.get("document_id") or "")
            doc_name = str(meta_dict.get("document_name") or "")
            expected_name = valid_docs.get(doc_id)
            if expected_name is None or (doc_name and doc_name != expected_name):
                orphan_count += 1
                group_key = f"{doc_id or 'SANS_ID'} · {doc_name or 'inconnu'}"
                orphan_groups[group_key] = orphan_groups.get(group_key, 0) + 1

        return {
            "available": True,
            "total_chunks": len(all_ids),
            "orphan_chunks": orphan_count,
            "orphan_groups": orphan_groups,
        }
    except Exception:
        return {"available": False, "total_chunks": 0, "orphan_chunks": 0, "orphan_groups": {}}


def index_document_chunks(
    doc_meta: dict,
    chunks: list[dict],
    persist_dir: Path = CHROMA_DIR,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> IndexResult:
    """Indexe par lots dans ChromaDB les passages d'un document ayant `rag_ready = True`."""
    doc_id = doc_meta.get("id", "")
    doc_name = doc_meta.get("name", doc_id)
    if not doc_meta.get("rag_ready") or not chunks:
        delete_document_chunks(doc_id, persist_dir=persist_dir)
        return IndexResult(
            success=False,
            indexed_count=0,
            error_message="Document non éligible à l'indexation (rag_ready = False ou aucun passage).",
        )

    if not is_chromadb_installed() or not is_embedding_backend_available():
        return IndexResult(
            success=False,
            indexed_count=0,
            error_message=(
                "ChromaDB ou le moteur d'embeddings (fastembed / sentence-transformers) "
                "n'est pas disponible dans cet environnement Python."
            ),
        )

    safe_batch_size = max(1, min(int(batch_size), 50))

    try:
        collection = _get_collection(persist_dir)
        # Supprime d'abord les anciens passages de ce document pour éviter tout doublon
        collection.delete(where={"document_id": doc_id})

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str | int]] = []

        for idx, chunk in enumerate(chunks, start=1):
            text = str(chunk.get("text", "")).strip()
            if not text:
                continue
            chunk_id = str(chunk.get("chunk_id") or f"{doc_id}_c{idx:04d}")
            article_hint = str(chunk.get("article_hint") or "Non précisé")
            article_num = _normalize_article_number(article_hint) or _normalize_article_number(text)

            ids.append(chunk_id)
            texts.append(text)
            metadatas.append(
                {
                    "document_id": str(doc_id),
                    "document_name": str(chunk.get("document_name") or doc_meta.get("name", "")),
                    "document_type": str(chunk.get("document_type") or doc_meta.get("type", "")),
                    "category": str(chunk.get("category") or doc_meta.get("category", "")),
                    "source_nature": str(
                        chunk.get("source_nature") or doc_meta.get("source_nature", "Officiel")
                    ),
                    "legal_status": str(
                        chunk.get("legal_status") or doc_meta.get("legal_status", "En vigueur")
                    ),
                    "year": int(chunk.get("year") or doc_meta.get("year", 2026)),
                    "page_number": int(chunk.get("page_number", 1)),
                    "article_hint": article_hint,
                    "article_number": article_num,
                    "referenced_articles": str(chunk.get("referenced_articles") or ""),
                    "extraction_method": str(chunk.get("extraction_method") or "text"),
                    "chunk_index": int(chunk.get("chunk_index", idx)),
                    "char_count": len(text),
                }
            )

        total = len(ids)
        if total == 0:
            return IndexResult(
                success=False,
                indexed_count=0,
                error_message="Aucun texte non vide à indexer pour ce document.",
            )

        if progress_callback:
            progress_callback(0, total, f"Préparation de l'indexation de « {doc_name} » ({total} passages)…")

        for start in range(0, total, safe_batch_size):
            end = min(start + safe_batch_size, total)
            batch_ids = ids[start:end]
            batch_texts = texts[start:end]
            batch_metas = metadatas[start:end]

            batch_embeddings = embed_passages(batch_texts)
            collection.upsert(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=batch_embeddings,
                metadatas=batch_metas,
            )

            if progress_callback:
                progress_callback(
                    end,
                    total,
                    f"Indexation ChromaDB de « {doc_name} » : {end}/{total} passage(s)…",
                )

        return IndexResult(
            success=True,
            indexed_count=total,
            indexed_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            error_message=None,
        )
    except Exception as exc:
        return IndexResult(
            success=False,
            indexed_count=0,
            error_message=f"Échec de l'indexation ChromaDB : {exc}",
        )


def update_document_metadata(
    doc_id: str,
    category: str | None = None,
    source_nature: str | None = None,
    legal_status: str | None = None,
    document_type: str | None = None,
    year: int | None = None,
    legal_reference: str | None = None,
    authority_rank: int | None = None,
    persist_dir: Path = CHROMA_DIR,
) -> bool:
    """Met à jour les métadonnées (catégorie, type, année, hiérarchie, statut) sans ré-encoder."""
    if not is_chromadb_installed():
        return False
    try:
        collection = _get_collection(persist_dir)
        existing = collection.get(where={"document_id": doc_id}, include=["metadatas"])
        ids = existing.get("ids") or []
        metadatas = existing.get("metadatas") or []
        if not ids:
            return True

        updated_metas = []
        for meta in metadatas:
            copy_meta = dict(meta or {})
            if category is not None:
                copy_meta["category"] = str(category)
            if source_nature is not None:
                copy_meta["source_nature"] = str(source_nature)
            if legal_status is not None:
                copy_meta["legal_status"] = str(legal_status)
            if document_type is not None:
                copy_meta["document_type"] = str(document_type)
            if year is not None:
                copy_meta["year"] = int(year)
            if legal_reference is not None:
                copy_meta["legal_reference"] = str(legal_reference)
            if authority_rank is not None:
                copy_meta["authority_rank"] = int(authority_rank)
            updated_metas.append(copy_meta)

        # Mise à jour par lots pour rester rapide même sur 2 800+ passages
        batch_sz = 500
        for start in range(0, len(ids), batch_sz):
            collection.update(
                ids=ids[start : start + batch_sz],
                metadatas=updated_metas[start : start + batch_sz],
            )
        return True
    except Exception:
        return False


def clear_vector_collection(persist_dir: Path = CHROMA_DIR) -> bool:
    """Réinitialise complètement la collection ChromaDB (utilisé pour réindexation complète)."""
    if not is_chromadb_installed():
        return False
    try:
        key = str(persist_dir.resolve())
        client = _get_client(persist_dir)
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass
        _COLLECTION_CACHE.pop(key, None)
        _get_collection(persist_dir)
        return True
    except Exception:
        return False


def _build_where_clause(
    category: str | None = None,
    document_type: str | None = None,
    year: int | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    article_number: str | None = None,
) -> dict | None:
    """Construit un filtre ChromaDB compatible (`$and` si plusieurs critères)."""
    conditions: list[dict] = []
    if category and category != "Toutes les catégories":
        conditions.append({"category": category})
    if document_type and document_type != "Tous les types":
        conditions.append({"document_type": document_type})
    if year is not None:
        conditions.append({"year": int(year)})
    if document_id:
        conditions.append({"document_id": document_id})
    elif document_ids:
        if len(document_ids) == 1:
            conditions.append({"document_id": document_ids[0]})
        else:
            conditions.append({"document_id": {"$in": list(document_ids)}})
    if article_number:
        conditions.append({"article_number": article_number})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def search_passages(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    document_type: str | None = None,
    year: int | None = None,
    article_filter: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    persist_dir: Path = CHROMA_DIR,
) -> list[dict]:
    """Recherche des passages par similarité sémantique (+ précision sur numéro d'article).

    Retourne une liste ordonnée de passages enrichis avec leur score de similarité
    et toutes les métadonnées (document, catégorie, année, page, article, méthode).
    """
    cleaned_query = query.strip()
    if not cleaned_query and not article_filter:
        return []

    if not is_chromadb_installed() or not is_embedding_backend_available():
        raise RuntimeError(
            "ChromaDB ou le moteur d'embeddings (fastembed / sentence-transformers) "
            "est indisponible dans cet environnement."
        )

    collection = _get_collection(persist_dir)
    total_count = int(collection.count())
    if total_count == 0:
        return []

    explicit_article = _normalize_article_number(article_filter)
    detected_articles = (
        [explicit_article]
        if explicit_article
        else _extract_all_article_numbers(cleaned_query)
    )

    results_by_id: dict[str, dict] = {}
    query_terms = _extract_query_terms(cleaned_query)

    # 1. Recherche directe par numéro(s) d'article (priorise les définitions sur les simples renvois)
    for art_num in detected_articles[:4]:
        art_where = _build_where_clause(
            category=category,
            document_type=document_type,
            year=year,
            document_id=document_id,
            document_ids=document_ids,
            article_number=art_num,
        )
        art_hits = collection.get(where=art_where, include=["documents", "metadatas"])
        for cid, doc_text, meta in zip(
            art_hits.get("ids") or [],
            art_hits.get("documents") or [],
            art_hits.get("metadatas") or [],
        ):
            if _is_footnote_only_chunk(doc_text) or _is_toc_chunk(doc_text):
                continue
            is_def = _is_article_heading_chunk(doc_text, art_num)
            lexical = _compute_lexical_score(query_terms, doc_text)
            base_score = 0.96 if is_def else 0.80
            base_sim = 0.91 if is_def else 0.84
            results_by_id[cid] = {
                "chunk_id": cid,
                "text": doc_text,
                "score": round(min(1.0, base_score + 0.03 * lexical), 4),
                "raw_similarity": base_sim,
                "lexical_score": round(lexical, 4),
                "match_type": "article_definition" if is_def else "article",
                "is_article_definition": is_def,
                **(meta or {}),
            }

    # 2. Recherche par similarité sémantique (vecteurs E5 + distance cosinus)
    if cleaned_query:
        sem_where = _build_where_clause(
            category=category,
            document_type=document_type,
            year=year,
            document_id=document_id,
            document_ids=document_ids,
            article_number=explicit_article if explicit_article else None,
        )
        query_vec = embed_query(cleaned_query)
        n_results = min(max(top_k * 3, 24), total_count)
        sem_hits = collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=sem_where,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (sem_hits.get("ids") or [[]])[0]
        docs_list = (sem_hits.get("documents") or [[]])[0]
        metas_list = (sem_hits.get("metadatas") or [[]])[0]
        dists_list = (sem_hits.get("distances") or [[]])[0]

        for cid, doc_text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            if _is_footnote_only_chunk(doc_text) or _is_toc_chunk(doc_text):
                continue
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            lexical = _compute_lexical_score(query_terms, doc_text)
            hybrid_score = min(1.0, similarity + 0.08 * lexical)
            if cid in results_by_id:
                is_def = bool(results_by_id[cid].get("is_article_definition"))
                boost = 0.12 if is_def else 0.06
                boosted = min(1.0, max(hybrid_score, 0.85 if is_def else 0.80) + boost)
                results_by_id[cid]["score"] = round(boosted, 4)
                results_by_id[cid]["raw_similarity"] = round(similarity, 4)
                results_by_id[cid]["lexical_score"] = round(lexical, 4)
                results_by_id[cid]["match_type"] = (
                    "article_definition+sémantique" if is_def else "article+sémantique"
                )
            else:
                results_by_id[cid] = {
                    "chunk_id": cid,
                    "text": doc_text,
                    "score": round(hybrid_score, 4),
                    "raw_similarity": round(similarity, 4),
                    "lexical_score": round(lexical, 4),
                    "match_type": "sémantique",
                    "is_article_definition": False,
                    **(meta or {}),
                }

    ranked = sorted(
        results_by_id.values(),
        key=lambda item: (
            item["score"],
            1 if item.get("is_article_definition") else 0,
            -int(item.get("authority_rank", 3)),
            -int(item.get("page_number", 0)),
        ),
        reverse=True,
    )
    return ranked[:top_k]
