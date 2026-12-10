"""Service de persistance, de traitement et d'indexation vectorielle des PDF.

Responsabilités :
- Réserver atomiquement un identifiant unique (`DOC-XXXX-<uuid6>`) dans
  `data/library/catalog.json` AVANT d'écrire le fichier PDF dans `data/uploads/`
  (prévient toute collision d'identifiant et tout fichier orphelin).
- Lancer l'extraction réelle page par page (`pdf_service`), l'OCR sélectif
  (`ocr_service`) et le découpage en passages (`chunking_service`).
- Indexer par lots de 50 passages (`batch_size=50`) dans ChromaDB avec suivi
  de progression (`progress_callback`).
- Synchroniser ChromaDB lors de tout reclassement, retraitement, suppression,
  réindexation complète ou nettoyage des orphelins (`sync_and_clean_orphans`).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
import json
import os
from pathlib import Path
import re
import uuid

from services.chunking_service import build_rag_chunks
from services.pdf_service import (
    STATUS_ERROR,
    STATUS_OCR_REQUIRED,
    STATUS_PROCESSED,
    extract_pdf_content,
)
from services.vector_service import (
    DEFAULT_UPSERT_BATCH_SIZE,
    clean_orphan_chunks,
    clear_vector_collection,
    count_document_chunks,
    delete_document_chunks,
    get_vector_store_status,
    index_document_chunks,
    inspect_orphan_chunks,
    update_document_metadata,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
LIBRARY_DIR = PROJECT_ROOT / "data" / "library"
PROCESSED_DIR = LIBRARY_DIR / "processed"
CATALOG_PATH = LIBRARY_DIR / "catalog.json"

STATUS_IN_PROGRESS = "En cours d'indexation"

DEFAULT_SOURCE_NATURE = "Officiel"
DEFAULT_LEGAL_STATUS = "En vigueur"

AUTHORITY_LABELS: dict[int, str] = {
    1: "Texte législatif applicable",
    2: "Loi de Finances / Doctrine officielle récente",
    3: "Doctrine administrative courante",
    4: "Source comptable ou complémentaire",
    5: "Doctrine historique / disposition ancienne",
}


def compute_legal_authority(doc: dict) -> tuple[int, str]:
    """Détermine le rang hiérarchique (1=plus fort à 5=historique) et son libellé juridique.

    Hiérarchie juridique marocaine :
    1. Textes législatifs applicables (ex. CGI 2026 en vigueur)
    2. Lois de Finances et notes circulaires d'application récentes (ex. Note Circulaire 737 LF 2026)
    3. Notes circulaires et doctrine administrative courante
    4. Documents comptables (CGNC) et sources complémentaires
    5. Documents historiques / dispositions anciennes (ex. Note Circulaire 717 d'avril 2011) ou archives
    """
    explicit = doc.get("authority_rank")
    if isinstance(explicit, int) and 1 <= explicit <= 5:
        return explicit, AUTHORITY_LABELS[explicit]

    doc_type = str(doc.get("type") or doc.get("document_type") or "").strip().lower()
    name = str(doc.get("name") or doc.get("document_name") or "").strip().lower()
    legal_status = str(doc.get("legal_status") or DEFAULT_LEGAL_STATUS).strip()
    try:
        year = int(doc.get("year") or 0)
    except (TypeError, ValueError):
        year = 0

    if legal_status == "Archive":
        return 5, AUTHORITY_LABELS[5]

    if "cgnc" in name or "normalisation comptable" in name:
        return 4, AUTHORITY_LABELS[4]

    if "717" in name or (year > 0 and year <= 2018 and "cgi" not in name):
        return 5, AUTHORITY_LABELS[5]

    if "code général des impôts" in doc_type or ("cgi" in name and "circulaire" not in name):
        if year == 0 or year >= 2024:
            return 1, AUTHORITY_LABELS[1]
        return 5, AUTHORITY_LABELS[5]

    if "loi de finances" in doc_type or ("circulaire" in doc_type and year >= 2024):
        return 2, AUTHORITY_LABELS[2]

    if "circulaire" in doc_type or "doctrine" in doc_type:
        if year > 0 and year <= 2018:
            return 5, AUTHORITY_LABELS[5]
        return 3, AUTHORITY_LABELS[3]

    return 4, AUTHORITY_LABELS[4]


def build_short_citation_label(doc_name: str, year: int | None = None, legal_reference: str | None = None) -> str:
    """Produit un libellé de citation court et propre (ex. `CGI 2026`, `Note Circulaire n° 717 Tome I (2011)`)."""
    if legal_reference and legal_reference.strip():
        return legal_reference.strip()
    cleaned = Path(doc_name).stem.replace("_", " ").strip()
    lower = cleaned.lower()
    if "cgi" in lower and "circulaire" not in lower:
        return f"CGI {year}" if year else "CGI"
    if "737" in lower:
        return f"Note Circulaire n° 737 (LF {year or 2026})"
    if "717" in lower:
        tome = "Tome II" if "tome ii" in lower or "tome 2" in lower else "Tome I"
        return f"Note Circulaire n° 717 — {tome} ({year or 2011})"
    if "cgnc" in lower:
        return "CGNC"
    return f"{cleaned} ({year})" if year and str(year) not in cleaned else cleaned

VECTOR_STATUS_INDEXED = "Indexé"
VECTOR_STATUS_IN_PROGRESS = "Indexation en cours"
VECTOR_STATUS_NOT_INDEXED = "Non indexé"
VECTOR_STATUS_ERROR = "Erreur d'indexation"

ProgressCallback = Callable[[int, int, str], None]

_ORPHAN_PREFIX_RE = re.compile(r"^DOC-\d{4}(?:-[0-9a-f]{6})?_", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def _ensure_storage_dirs() -> None:
    """Crée les dossiers locaux nécessaires s'ils n'existent pas."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _atomic_write_json(path: Path, payload: dict | list) -> None:
    """Écrit un fichier JSON de manière atomique (fichier temporaire puis remplacement)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _to_relative_path(path: Path) -> str:
    """Stocke un chemin relatif propre par rapport au dossier du projet."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def resolve_document_path(stored_path: str | None) -> Path | None:
    """Résout un chemin enregistré (relatif ou absolu, POSIX ou Windows) vers un objet Path."""
    if not stored_path:
        return None
    normalized = str(stored_path).strip().replace("\\", "/")
    candidate = Path(normalized)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        # Repli portable si un chemin absolu Windows a été enregistré ailleurs
        for marker in ("data/uploads/", "data/library/"):
            idx = normalized.lower().find(marker)
            if idx != -1:
                return PROJECT_ROOT / normalized[idx:]
        return candidate
    return PROJECT_ROOT / candidate


def _format_size(num_bytes: int) -> str:
    """Formate une taille de fichier en Ko ou Mo."""
    if num_bytes < 1024 * 1024:
        return f"{max(1, round(num_bytes / 1024))} Ko"
    return f"{num_bytes / (1024 * 1024):.1f} Mo".replace(".", ",")


def _safe_filename(filename: str) -> str:
    """Nettoie le nom du fichier PDF pour un enregistrement local sûr."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned


def _generate_unique_doc_id(payload: dict) -> tuple[str, int]:
    """Génère un identifiant strictement unique (séquence + suffixe UUID court)."""
    existing_ids = {str(doc.get("id", "")) for doc in payload.get("documents", [])}
    next_seq = int(payload.get("last_seq", 0)) + 1
    while True:
        candidate = f"DOC-{next_seq:04d}-{uuid.uuid4().hex[:6]}"
        if candidate not in existing_ids:
            return candidate, next_seq
        next_seq += 1


def _load_catalog_payload() -> dict:
    """Charge le fichier catalog.json (ou retourne une structure vierge)."""
    _ensure_storage_dirs()
    if not CATALOG_PATH.exists():
        return {"version": 1, "last_seq": 0, "documents": []}
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("documents"), list):
            data.setdefault("version", 1)
            data.setdefault("last_seq", len(data["documents"]))
            return data
    except Exception:
        pass
    return {"version": 1, "last_seq": 0, "documents": []}


def _save_catalog_payload(payload: dict) -> None:
    """Enregistre le catalogue persistant sur disque."""
    _ensure_storage_dirs()
    _atomic_write_json(CATALOG_PATH, payload)


def _upsert_catalog_document(doc_meta: dict) -> None:
    """Met à jour ou insère atomiquement une fiche documentaire dans catalog.json."""
    payload = _load_catalog_payload()
    docs = payload["documents"]
    for idx, existing in enumerate(docs):
        if existing.get("id") == doc_meta["id"]:
            docs[idx] = doc_meta
            _save_catalog_payload(payload)
            return
    docs.insert(0, doc_meta)
    _save_catalog_payload(payload)


def _normalize_doc_defaults(doc: dict) -> dict:
    """Garantit les valeurs rétrocompatibles (`Officiel` / `En vigueur`) sur chaque fiche."""
    doc.setdefault("source_nature", DEFAULT_SOURCE_NATURE)
    doc.setdefault("legal_status", DEFAULT_LEGAL_STATUS)
    return doc


def load_documents() -> list[dict]:
    """Charge tous les documents persistés depuis le disque."""
    payload = _load_catalog_payload()
    documents = [_normalize_doc_defaults(doc) for doc in payload["documents"]]
    documents.sort(key=lambda item: (item.get("added_at", ""), item.get("id", "")), reverse=True)
    return documents


def load_processed_content(doc: dict) -> dict | None:
    """Charge le détail extrait (pages + passages RAG) d'un document traité."""
    proc_path = resolve_document_path(doc.get("processed_path"))
    if not proc_path or not proc_path.exists():
        return None
    try:
        return json.loads(proc_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _apply_vector_indexing(
    doc_meta: dict,
    chunks: list[dict],
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Synchronise par lots les passages d'un document dans ChromaDB selon `rag_ready`."""
    if not doc_meta.get("rag_ready") or not chunks:
        delete_document_chunks(doc_meta["id"])
        doc_meta["vector_indexed"] = False
        doc_meta["vector_status"] = VECTOR_STATUS_NOT_INDEXED
        doc_meta["indexed_chunks_count"] = 0
        doc_meta["indexed_at"] = None
        doc_meta["vector_error"] = None
        return doc_meta

    res = index_document_chunks(
        doc_meta=doc_meta,
        chunks=chunks,
        batch_size=batch_size,
        progress_callback=progress_callback,
    )
    if res.success:
        doc_meta["vector_indexed"] = True
        doc_meta["vector_status"] = VECTOR_STATUS_INDEXED
        doc_meta["indexed_chunks_count"] = res.indexed_count
        doc_meta["indexed_at"] = res.indexed_at
        doc_meta["vector_error"] = None
    else:
        doc_meta["vector_indexed"] = False
        doc_meta["vector_status"] = VECTOR_STATUS_ERROR
        doc_meta["indexed_chunks_count"] = 0
        doc_meta["indexed_at"] = None
        doc_meta["vector_error"] = res.error_message
    return doc_meta


def _process_and_store_pdf(
    doc_meta: dict,
    pdf_path: Path,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Extrait le texte du PDF, applique l'OCR sélectif, découpe et indexe par lots."""
    if progress_callback:
        progress_callback(0, 100, f"Extraction du texte et OCR éventuel de « {doc_meta['name']} »…")

    extraction = extract_pdf_content(pdf_path)
    processed_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    doc_meta["page_count"] = extraction.page_count
    doc_meta["extracted_pages_count"] = extraction.extracted_pages_count
    doc_meta["text_pages_count"] = extraction.text_pages_count
    doc_meta["ocr_pages_count"] = extraction.ocr_pages_count
    doc_meta["ocr_applied"] = extraction.ocr_applied
    doc_meta["ocr_engine_used"] = extraction.ocr_engine_used
    doc_meta["ocr_pages"] = extraction.ocr_pages
    doc_meta["empty_pages"] = extraction.empty_pages
    doc_meta["total_chars"] = extraction.total_chars
    doc_meta["needs_ocr"] = extraction.needs_ocr
    doc_meta["error_message"] = extraction.error_message
    doc_meta["processing_note"] = extraction.processing_note
    doc_meta["processed_at"] = processed_at

    processed_file = PROCESSED_DIR / f"{doc_meta['id']}.json"

    if extraction.status == STATUS_PROCESSED and extraction.text_extracted:
        if progress_callback:
            progress_callback(15, 100, f"Découpage en passages de « {doc_meta['name']} »…")

        chunks = build_rag_chunks(doc_meta=doc_meta, pages=extraction.pages)
        if not chunks:
            doc_meta["processing_status"] = STATUS_OCR_REQUIRED
            doc_meta["text_extracted"] = False
            doc_meta["needs_ocr"] = True
            doc_meta["rag_ready"] = False
            doc_meta["chunk_count"] = 0
            doc_meta["processed_path"] = None
            doc_meta["error_message"] = (
                "Aucun passage exploitable n'a pu être généré à partir du texte extrait. "
                "Vérifiez la lisibilité du document."
            )
            if processed_file.exists():
                processed_file.unlink(missing_ok=True)
            return _apply_vector_indexing(doc_meta, [])

        processed_payload = {
            "document_id": doc_meta["id"],
            "document_name": doc_meta["name"],
            "document_type": doc_meta["type"],
            "category": doc_meta["category"],
            "source_nature": doc_meta.get("source_nature", DEFAULT_SOURCE_NATURE),
            "legal_status": doc_meta.get("legal_status", DEFAULT_LEGAL_STATUS),
            "year": doc_meta["year"],
            "processed_at": processed_at,
            "page_count": extraction.page_count,
            "extracted_pages_count": extraction.extracted_pages_count,
            "text_pages_count": extraction.text_pages_count,
            "ocr_pages_count": extraction.ocr_pages_count,
            "ocr_applied": extraction.ocr_applied,
            "ocr_engine_used": extraction.ocr_engine_used,
            "ocr_pages": extraction.ocr_pages,
            "empty_pages": extraction.empty_pages,
            "chunk_count": len(chunks),
            "pages": [
                {
                    "page_number": p.page_number,
                    "extraction_method": p.extraction_method,
                    "char_count": p.char_count,
                    "alnum_count": p.alnum_count,
                    "has_images": p.has_images,
                    "text": p.text,
                }
                for p in extraction.pages
            ],
            "chunks": chunks,
        }
        _atomic_write_json(processed_file, processed_payload)

        doc_meta["processing_status"] = STATUS_PROCESSED
        doc_meta["text_extracted"] = True
        doc_meta["rag_ready"] = True
        doc_meta["chunk_count"] = len(chunks)
        doc_meta["processed_path"] = _to_relative_path(processed_file)
        # Sauvegarde intermédiaire après extraction afin de conserver le progrès même en cas d'interruption
        _upsert_catalog_document(doc_meta)

        def _mapped_index_progress(done: int, total: int, msg: str) -> None:
            if progress_callback:
                scaled = 20 + int(80 * (done / max(total, 1)))
                progress_callback(min(100, scaled), 100, msg)

        return _apply_vector_indexing(
            doc_meta,
            chunks,
            batch_size=batch_size,
            progress_callback=_mapped_index_progress if progress_callback else None,
        )

    # Cas OCR requis ou Erreur : aucun passage généré ni indexé
    doc_meta["processing_status"] = extraction.status
    doc_meta["text_extracted"] = False
    doc_meta["rag_ready"] = False
    doc_meta["chunk_count"] = 0
    doc_meta["processed_path"] = None
    if processed_file.exists():
        processed_file.unlink(missing_ok=True)
    if progress_callback:
        progress_callback(100, 100, f"Traitement terminé pour « {doc_meta['name']} » ({extraction.status}).")
    return _apply_vector_indexing(doc_meta, [])


def add_pdf_bytes(
    filename: str,
    raw_bytes: bytes,
    doc_type: str,
    category: str,
    year: int,
    source_nature: str = DEFAULT_SOURCE_NATURE,
    legal_status: str = DEFAULT_LEGAL_STATUS,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Réserve atomiquement un ID unique, sauvegarde le PDF, extrait et indexe par lots."""
    _ensure_storage_dirs()
    payload = _load_catalog_payload()

    doc_id, next_seq = _generate_unique_doc_id(payload)
    safe_name = _safe_filename(filename)
    target_path = UPLOAD_DIR / f"{doc_id}_{safe_name}"

    doc_meta = {
        "id": doc_id,
        "name": Path(filename).name,
        "type": doc_type,
        "category": category,
        "source_nature": source_nature or DEFAULT_SOURCE_NATURE,
        "legal_status": legal_status or DEFAULT_LEGAL_STATUS,
        "year": int(year),
        "added_at": date.today().isoformat(),
        "size_label": _format_size(len(raw_bytes)),
        "file_path": _to_relative_path(target_path),
        "processed_path": None,
        "processing_status": STATUS_IN_PROGRESS,
        "text_extracted": False,
        "needs_ocr": False,
        "rag_ready": False,
        "page_count": 0,
        "extracted_pages_count": 0,
        "text_pages_count": 0,
        "ocr_pages_count": 0,
        "ocr_applied": False,
        "ocr_engine_used": None,
        "ocr_pages": [],
        "empty_pages": [],
        "total_chars": 0,
        "chunk_count": 0,
        "vector_indexed": False,
        "vector_status": VECTOR_STATUS_IN_PROGRESS,
        "indexed_chunks_count": 0,
        "indexed_at": None,
        "vector_error": None,
        "error_message": None,
        "processing_note": None,
        "processed_at": None,
    }

    # 1. Réservation atomique immédiate dans catalog.json AVANT écriture du PDF sur disque
    payload["last_seq"] = next_seq
    payload["documents"].insert(0, doc_meta)
    _save_catalog_payload(payload)

    # 2. Écriture du PDF original
    target_path.write_bytes(raw_bytes)

    # 3. Extraction + découpage + indexation par lots
    doc_meta = _process_and_store_pdf(
        doc_meta,
        target_path,
        batch_size=batch_size,
        progress_callback=progress_callback,
    )

    # 4. Persistance atomique de l'état final
    _upsert_catalog_document(doc_meta)
    return doc_meta


def add_pdf_document(
    uploaded_file,
    doc_type: str,
    category: str,
    year: int,
    source_nature: str = DEFAULT_SOURCE_NATURE,
    legal_status: str = DEFAULT_LEGAL_STATUS,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Point d'entrée Streamlit pour importer un UploadedFile PDF."""
    return add_pdf_bytes(
        filename=uploaded_file.name,
        raw_bytes=uploaded_file.getvalue(),
        doc_type=doc_type,
        category=category,
        year=year,
        source_nature=source_nature,
        legal_status=legal_status,
        batch_size=batch_size,
        progress_callback=progress_callback,
    )


def reprocess_document(
    doc_id: str,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict | None:
    """Relance l'extraction, le découpage et l'indexation par lots d'un document."""
    payload = _load_catalog_payload()
    for doc in payload["documents"]:
        if doc["id"] == doc_id:
            pdf_path = resolve_document_path(doc.get("file_path"))
            if not pdf_path or not pdf_path.exists():
                doc["processing_status"] = STATUS_ERROR
                doc["text_extracted"] = False
                doc["rag_ready"] = False
                doc["error_message"] = "Fichier PDF original introuvable sur le disque."
                doc = _apply_vector_indexing(doc, [])
            else:
                doc["processing_status"] = STATUS_IN_PROGRESS
                doc["vector_status"] = VECTOR_STATUS_IN_PROGRESS
                _upsert_catalog_document(doc)
                doc = _process_and_store_pdf(
                    doc,
                    pdf_path,
                    batch_size=batch_size,
                    progress_callback=progress_callback,
                )
            _upsert_catalog_document(doc)
            return doc
    return None


def reindex_all_documents(
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Vide ChromaDB et réindexe par lots tous les documents éligibles (`rag_ready=True`)."""
    payload = _load_catalog_payload()
    documents = payload["documents"]

    if not clear_vector_collection():
        return {
            "success": False,
            "total_docs": len(documents),
            "eligible_docs": sum(1 for d in documents if d.get("rag_ready")),
            "indexed_docs": 0,
            "indexed_chunks": 0,
            "failed_docs": 0,
            "error": (
                "Impossible d'initialiser ChromaDB dans cet environnement Python. "
                "Lancez l'application avec `.venv312`."
            ),
        }

    # Prépare les chunks pour calculer une progression globale exacte
    doc_chunks_map: dict[str, list[dict]] = {}
    total_chunks_to_index = 0
    eligible_docs = 0

    for doc in documents:
        if not doc.get("rag_ready"):
            continue
        eligible_docs += 1
        processed = load_processed_content(doc)
        chunks = (processed or {}).get("chunks", [])
        doc_chunks_map[doc["id"]] = chunks
        total_chunks_to_index += len(chunks)

    if progress_callback:
        progress_callback(
            0,
            max(total_chunks_to_index, 1),
            f"Réindexation de {eligible_docs} document(s) ({total_chunks_to_index} passage(s))…",
        )

    indexed_docs = 0
    indexed_chunks = 0
    failed_docs = 0
    chunks_completed_before = 0

    for idx, doc in enumerate(documents):
        if not doc.get("rag_ready"):
            doc["vector_indexed"] = False
            doc["vector_status"] = VECTOR_STATUS_NOT_INDEXED
            doc["indexed_chunks_count"] = 0
            doc["indexed_at"] = None
            doc["vector_error"] = None
            documents[idx] = doc
            continue

        chunks = doc_chunks_map.get(doc["id"], [])
        if not chunks:
            pdf_path = resolve_document_path(doc.get("file_path"))
            if pdf_path and pdf_path.exists():
                doc = _process_and_store_pdf(
                    doc,
                    pdf_path,
                    batch_size=batch_size,
                    progress_callback=progress_callback,
                )
                documents[idx] = doc
                if doc.get("vector_indexed"):
                    indexed_docs += 1
                    indexed_chunks += int(doc.get("indexed_chunks_count", 0))
                else:
                    failed_docs += 1
                continue

        offset = chunks_completed_before
        total_global = max(total_chunks_to_index, 1)

        def _global_doc_progress(done: int, _doc_total: int, msg: str, _offset: int = offset) -> None:
            if progress_callback:
                progress_callback(min(_offset + done, total_global), total_global, msg)

        doc = _apply_vector_indexing(
            doc,
            chunks,
            batch_size=batch_size,
            progress_callback=_global_doc_progress if progress_callback else None,
        )
        chunks_completed_before += len(chunks)
        documents[idx] = doc
        if doc.get("vector_indexed"):
            indexed_docs += 1
            indexed_chunks += int(doc.get("indexed_chunks_count", 0))
        else:
            failed_docs += 1

    payload["documents"] = documents
    _save_catalog_payload(payload)

    if progress_callback:
        progress_callback(
            max(total_chunks_to_index, 1),
            max(total_chunks_to_index, 1),
            f"Réindexation terminée : {indexed_chunks} passage(s) dans ChromaDB.",
        )

    return {
        "success": failed_docs == 0,
        "total_docs": len(documents),
        "eligible_docs": eligible_docs,
        "indexed_docs": indexed_docs,
        "indexed_chunks": indexed_chunks,
        "failed_docs": failed_docs,
        "error": None if failed_docs == 0 else f"{failed_docs} document(s) en échec d'indexation.",
    }


def _infer_orphan_metadata(pdf_path: Path) -> tuple[str, str, str, int]:
    """Déduit un nom propre, un type, une catégorie et une année pour un PDF orphelin."""
    original_name = _ORPHAN_PREFIX_RE.sub("", pdf_path.name) or pdf_path.name
    lowered = original_name.lower()

    if "cgi" in lowered or "code_general" in lowered or "code_g_n_ral" in lowered:
        doc_type = "Code Général des Impôts (CGI)"
    elif "circulaire" in lowered or "dgi" in lowered:
        doc_type = "Note circulaire DGI"
    elif "loi" in lowered and "finance" in lowered:
        doc_type = "Loi de Finances"
    else:
        doc_type = "Autre document PDF"

    year_match = _YEAR_RE.search(original_name)
    year = int(year_match.group(1)) if year_match else date.today().year
    return original_name, doc_type, "Fiscalité générale", year


def _find_orphan_files(documents: list[dict]) -> tuple[list[Path], list[Path]]:
    """Identifie les PDF dans `data/uploads/` et les JSON dans `processed/` absents du catalogue."""
    _ensure_storage_dirs()
    referenced_pdfs = {
        resolve_document_path(d.get("file_path")).resolve()
        for d in documents
        if d.get("file_path") and resolve_document_path(d.get("file_path")) is not None
    }
    referenced_processed = {
        resolve_document_path(d.get("processed_path")).resolve()
        for d in documents
        if d.get("processed_path") and resolve_document_path(d.get("processed_path")) is not None
    }

    orphan_pdfs = sorted(
        [p for p in UPLOAD_DIR.glob("*.pdf") if p.resolve() not in referenced_pdfs]
    )
    orphan_processed = sorted(
        [p for p in PROCESSED_DIR.glob("*.json") if p.resolve() not in referenced_processed]
    )
    return orphan_pdfs, orphan_processed


def inspect_library_consistency() -> dict:
    """Diagnostique en lecture seule la cohérence catalogue / fichiers / ChromaDB."""
    documents = load_documents()
    valid_docs = {
        doc["id"]: doc["name"]
        for doc in documents
        if doc.get("rag_ready") and doc.get("vector_indexed")
    }

    orphan_pdfs, orphan_processed = _find_orphan_files(documents)
    chroma_check = inspect_orphan_chunks(valid_docs)

    catalog_chunks_sum = sum(
        int(doc.get("indexed_chunks_count", 0))
        for doc in documents
        if doc.get("vector_indexed")
    )
    chroma_chunks_count = int(chroma_check.get("total_chunks", 0))
    orphan_chunks_count = int(chroma_check.get("orphan_chunks", 0))
    in_progress_docs = [
        doc["id"] for doc in documents if doc.get("processing_status") == STATUS_IN_PROGRESS
    ]

    is_consistent = (
        len(orphan_pdfs) == 0
        and len(orphan_processed) == 0
        and orphan_chunks_count == 0
        and len(in_progress_docs) == 0
        and (not chroma_check.get("available") or catalog_chunks_sum == chroma_chunks_count)
    )

    return {
        "is_consistent": is_consistent,
        "catalog_docs_count": len(documents),
        "catalog_chunks_sum": catalog_chunks_sum,
        "chroma_available": bool(chroma_check.get("available")),
        "chroma_chunks_count": chroma_chunks_count,
        "orphan_chunks_count": orphan_chunks_count,
        "orphan_chunk_groups": chroma_check.get("orphan_groups", {}),
        "orphan_pdfs": [p.name for p in orphan_pdfs],
        "orphan_processed": [p.name for p in orphan_processed],
        "in_progress_docs": in_progress_docs,
    }


def sync_and_clean_orphans(
    reintegrate_orphan_pdfs: bool = True,
    remove_orphan_pdfs: bool = False,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Synchronise `catalog.json`, `data/uploads/`, `processed/` et ChromaDB.

    - Supprime de ChromaDB tout passage orphelin (`document_id` absent ou `document_name` incohérent).
    - Répare tout document du catalogue dont le compte ChromaDB diverge ou est resté en cours.
    - Pour les PDF orphelins de `data/uploads/` :
        * `reintegrate_orphan_pdfs=True` : les réintègre proprement sous un nouvel ID unique
          avec extraction + indexation par lots, puis supprime l'ancien fichier orphelin.
        * `remove_orphan_pdfs=True` (et `reintegrate_orphan_pdfs=False`) : supprime les PDF orphelins.
    - Nettoie les fichiers `processed/*.json` orphelins.
    """
    _ensure_storage_dirs()
    if progress_callback:
        progress_callback(0, 100, "Diagnostic de la base documentaire et de ChromaDB…")

    payload = _load_catalog_payload()
    documents = payload["documents"]
    valid_docs = {
        doc["id"]: doc["name"]
        for doc in documents
        if doc.get("rag_ready") and doc.get("vector_indexed")
    }

    # 1. Suppression des vecteurs orphelins dans ChromaDB
    chroma_clean = clean_orphan_chunks(valid_docs)
    orphan_vectors_removed = int(chroma_clean.get("removed_chunks", 0))

    if progress_callback:
        progress_callback(
            15,
            100,
            f"Nettoyage ChromaDB : {orphan_vectors_removed} passage(s) orphelin(s) supprimé(s).",
        )

    # 2. Vérification et réparation des documents déjà dans catalog.json
    repaired_docs: list[str] = []
    for doc in list(documents):
        doc_id = doc["id"]
        if doc.get("processing_status") == STATUS_IN_PROGRESS:
            reprocess_document(doc_id, batch_size=batch_size, progress_callback=progress_callback)
            repaired_docs.append(doc["name"])
            continue

        if doc.get("rag_ready"):
            real_count = count_document_chunks(doc_id)
            expected_count = int(doc.get("indexed_chunks_count", 0))
            if not doc.get("vector_indexed") or real_count != expected_count or real_count == 0:
                processed = load_processed_content(doc)
                chunks = (processed or {}).get("chunks", [])
                if chunks:
                    doc = _apply_vector_indexing(
                        doc,
                        chunks,
                        batch_size=batch_size,
                        progress_callback=progress_callback,
                    )
                    _upsert_catalog_document(doc)
                else:
                    reprocess_document(doc_id, batch_size=batch_size, progress_callback=progress_callback)
                repaired_docs.append(doc["name"])

    # 3. Traitement des fichiers PDF orphelins dans data/uploads/
    current_docs = load_documents()
    orphan_pdfs, _ = _find_orphan_files(current_docs)
    orphan_pdfs_found = [p.name for p in orphan_pdfs]
    reintegrated_docs: list[dict] = []
    removed_orphan_pdfs: list[str] = []

    for idx_pdf, orphan_path in enumerate(orphan_pdfs, start=1):
        if reintegrate_orphan_pdfs:
            clean_name, doc_type, category, year = _infer_orphan_metadata(orphan_path)
            raw_bytes = orphan_path.read_bytes()

            def _reintegrate_cb(done: int, total: int, msg: str, _i: int = idx_pdf) -> None:
                if progress_callback:
                    base = 20 + int(70 * ((_i - 1) / max(len(orphan_pdfs), 1)))
                    span = int(70 / max(len(orphan_pdfs), 1))
                    pct = base + int(span * (done / max(total, 1)))
                    progress_callback(min(95, pct), 100, f"Réintégration ({clean_name}) : {msg}")

            created = add_pdf_bytes(
                filename=clean_name,
                raw_bytes=raw_bytes,
                doc_type=doc_type,
                category=category,
                year=year,
                batch_size=batch_size,
                progress_callback=_reintegrate_cb if progress_callback else None,
            )
            reintegrated_docs.append(
                {
                    "old_file": orphan_path.name,
                    "new_id": created["id"],
                    "name": created["name"],
                    "indexed_chunks": created.get("indexed_chunks_count", 0),
                }
            )
            # Supprime l'ancien fichier orphelin maintenant qu'une copie propre existe sous le nouvel ID
            orphan_path.unlink(missing_ok=True)
        elif remove_orphan_pdfs:
            orphan_path.unlink(missing_ok=True)
            removed_orphan_pdfs.append(orphan_path.name)

    # 4. Nettoyage des fichiers processed/*.json orphelins
    final_docs = load_documents()
    _, orphan_processed = _find_orphan_files(final_docs)
    orphan_processed_removed: list[str] = []
    for proc_file in orphan_processed:
        proc_file.unlink(missing_ok=True)
        orphan_processed_removed.append(proc_file.name)

    # 5. Vérification finale de l'égalité stricte catalogue == ChromaDB
    catalog_chunks_sum = sum(
        int(doc.get("indexed_chunks_count", 0))
        for doc in final_docs
        if doc.get("vector_indexed")
    )
    chroma_status = get_vector_store_status()
    chroma_chunks_count = int(chroma_status.total_chunks)
    is_consistent = chroma_status.available and (catalog_chunks_sum == chroma_chunks_count)

    if progress_callback:
        progress_callback(
            100,
            100,
            f"Synchronisation terminée : {catalog_chunks_sum} passage(s) catalogue = {chroma_chunks_count} ChromaDB.",
        )

    return {
        "success": bool(chroma_clean.get("success", True)),
        "is_consistent": is_consistent,
        "orphan_vectors_removed": orphan_vectors_removed,
        "orphan_vector_groups": chroma_clean.get("orphan_groups", {}),
        "orphan_pdfs_found": orphan_pdfs_found,
        "reintegrated_docs": reintegrated_docs,
        "removed_orphan_pdfs": removed_orphan_pdfs,
        "orphan_processed_removed": orphan_processed_removed,
        "repaired_docs": repaired_docs,
        "catalog_docs_count": len(final_docs),
        "catalog_chunks_sum": catalog_chunks_sum,
        "chroma_chunks_count": chroma_chunks_count,
    }


def update_document_classification(
    doc_id: str,
    category: str | None = None,
    source_nature: str | None = None,
    legal_status: str | None = None,
    doc_type: str | None = None,
    year: int | None = None,
    legal_reference: str | None = None,
    authority_rank: int | None = None,
) -> bool:
    """Met à jour durablement les métadonnées (catalogue + JSON + ChromaDB) sans ré-encoder."""
    payload = _load_catalog_payload()
    updated = False
    for doc in payload["documents"]:
        if doc["id"] == doc_id:
            if category is not None:
                doc["category"] = category
            if source_nature is not None:
                doc["source_nature"] = source_nature
            if legal_status is not None:
                doc["legal_status"] = legal_status
            if doc_type is not None:
                doc["type"] = doc_type
            if year is not None:
                doc["year"] = int(year)
            if legal_reference is not None:
                doc["legal_reference"] = legal_reference
            if authority_rank is not None:
                doc["authority_rank"] = int(authority_rank)
            else:
                doc.pop("authority_rank", None)
                rank, _ = compute_legal_authority(doc)
                doc["authority_rank"] = rank
            updated = True

            proc_path = resolve_document_path(doc.get("processed_path"))
            if proc_path and proc_path.exists():
                try:
                    proc_data = json.loads(proc_path.read_text(encoding="utf-8"))
                    if category is not None:
                        proc_data["category"] = category
                    if source_nature is not None:
                        proc_data["source_nature"] = source_nature
                    if legal_status is not None:
                        proc_data["legal_status"] = legal_status
                    if doc_type is not None:
                        proc_data["type"] = doc_type
                    if year is not None:
                        proc_data["year"] = int(year)
                    if legal_reference is not None:
                        proc_data["legal_reference"] = legal_reference
                    proc_data["authority_rank"] = doc["authority_rank"]
                    for chunk in proc_data.get("chunks", []):
                        if category is not None:
                            chunk["category"] = category
                        if source_nature is not None:
                            chunk["source_nature"] = source_nature
                        if legal_status is not None:
                            chunk["legal_status"] = legal_status
                        if doc_type is not None:
                            chunk["document_type"] = doc_type
                        if year is not None:
                            chunk["year"] = int(year)
                        if legal_reference is not None:
                            chunk["legal_reference"] = legal_reference
                        chunk["authority_rank"] = doc["authority_rank"]
                    _atomic_write_json(proc_path, proc_data)
                except Exception:
                    pass
            if doc.get("vector_indexed"):
                update_document_metadata(
                    doc_id=doc_id,
                    category=category,
                    source_nature=source_nature,
                    legal_status=legal_status,
                    document_type=doc_type,
                    year=year,
                    legal_reference=legal_reference,
                    authority_rank=doc["authority_rank"],
                )
            break

    if updated:
        _save_catalog_payload(payload)
    return updated


def update_document_category(doc_id: str, new_category: str) -> bool:
    """Met à jour durablement la catégorie dans le catalogue, les passages JSON et ChromaDB."""
    return update_document_classification(doc_id=doc_id, category=new_category)


def delete_document(doc_id: str) -> list[dict]:
    """Supprime durablement un document, son PDF, ses données extraites et ses vecteurs ChromaDB."""
    payload = _load_catalog_payload()
    remaining: list[dict] = []

    for doc in payload["documents"]:
        if doc["id"] == doc_id:
            pdf_path = resolve_document_path(doc.get("file_path"))
            if pdf_path and pdf_path.exists():
                pdf_path.unlink(missing_ok=True)
            proc_path = resolve_document_path(doc.get("processed_path"))
            if proc_path and proc_path.exists():
                proc_path.unlink(missing_ok=True)
            delete_document_chunks(doc_id)
            continue
        remaining.append(doc)

    payload["documents"] = remaining
    _save_catalog_payload(payload)
    return remaining


def filter_documents(
    documents: list[dict],
    query: str = "",
    category: str = "Toutes les catégories",
    doc_type: str = "Tous les types",
    status: str = "Tous les statuts",
) -> list[dict]:
    """Filtre les documents par nom, catégorie, type et statut de traitement."""
    q = query.strip().lower()
    results: list[dict] = []
    for doc in documents:
        if category != "Toutes les catégories" and doc.get("category") != category:
            continue
        if doc_type != "Tous les types" and doc.get("type") != doc_type:
            continue
        if status != "Tous les statuts" and doc.get("processing_status") != status:
            continue
        if q:
            haystack = " ".join(
                [
                    doc.get("name", ""),
                    doc.get("type", ""),
                    doc.get("category", ""),
                    doc.get("processing_status", ""),
                    doc.get("vector_status", ""),
                    str(doc.get("year", "")),
                ]
            ).lower()
            if q not in haystack:
                continue
        results.append(doc)

    results.sort(key=lambda item: (item.get("added_at", ""), item.get("id", "")), reverse=True)
    return results
