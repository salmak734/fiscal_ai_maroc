"""Service d'extraction réelle du texte des fichiers PDF (page par page + OCR sélectif).

Utilise `pypdf` pour l'extraction directe des pages contenant déjà du texte,
et délègue uniquement les pages scannées (sans couche texte exploitable) au
module `ocr_service` (Tesseract OCR ou OCR natif Windows FR/EN).

Garanties :
- Aucune exécution OCR inutile sur les PDF classiques contenant déjà du texte.
- Conservation stricte du numéro exact de chaque page (1-indexé).
- Prise en charge des PDF mixtes (certaines pages texte, d'autres scannées).
- Un document n'est jamais marqué comme traité si aucun texte exploitable n'a
  pu être extrait ni reconnu par OCR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from services.ocr_service import ocr_pdf_pages

STATUS_PROCESSED = "Traité"
STATUS_OCR_REQUIRED = "OCR requis"
STATUS_ERROR = "Erreur"

# Seuils conservateurs pour distinguer une page texte exploitable d'une page scannée
MIN_PAGE_ALNUM_CHARS = 25
MIN_DOC_ALNUM_CHARS = 30


@dataclass
class ExtractedPage:
    """Contenu extrait d'une page individuelle d'un document PDF."""

    page_number: int
    text: str
    char_count: int
    alnum_count: int
    has_images: bool
    extraction_method: str = "text"  # "text" | "ocr" | "none"


@dataclass
class PdfExtractionResult:
    """Résultat complet de l'analyse, de l'extraction et de l'OCR éventuel d'un PDF."""

    status: str
    text_extracted: bool
    needs_ocr: bool
    page_count: int = 0
    extracted_pages_count: int = 0
    text_pages_count: int = 0
    ocr_pages_count: int = 0
    ocr_applied: bool = False
    ocr_engine_used: str | None = None
    ocr_pages: list[int] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)
    total_chars: int = 0
    pages: list[ExtractedPage] = field(default_factory=list)
    error_message: str | None = None
    processing_note: str | None = None


def _clean_page_text(raw_text: str) -> str:
    """Nettoie le texte brut d'une page tout en préservant les paragraphes."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _count_alnum(text: str) -> int:
    """Compte le nombre de caractères alphanumériques significatifs."""
    return sum(1 for ch in text if ch.isalnum())


def _page_has_images(page) -> bool:
    """Vérifie sans risque si une page PDF contient des images embarquées."""
    try:
        return len(page.images) > 0
    except Exception:
        return False


def _format_page_list(page_nums: list[int], limit: int = 8) -> str:
    preview = ", ".join(str(p) for p in page_nums[:limit])
    suffix = "…" if len(page_nums) > limit else ""
    return f"{preview}{suffix}"


def extract_pdf_content(pdf_path: Path, enable_ocr: bool = True) -> PdfExtractionResult:
    """Lit un PDF page par page et applique l'OCR uniquement aux pages scannées."""
    if not pdf_path.exists():
        return PdfExtractionResult(
            status=STATUS_ERROR,
            text_extracted=False,
            needs_ocr=False,
            error_message="Le fichier PDF est introuvable sur le disque.",
        )

    try:
        reader = PdfReader(str(pdf_path))
    except PdfReadError:
        return PdfExtractionResult(
            status=STATUS_ERROR,
            text_extracted=False,
            needs_ocr=False,
            error_message=(
                "Impossible de lire ce fichier PDF : le document semble corrompu "
                "ou ne respecte pas le format PDF."
            ),
        )
    except Exception as exc:
        return PdfExtractionResult(
            status=STATUS_ERROR,
            text_extracted=False,
            needs_ocr=False,
            error_message=f"Erreur inattendue lors de l'ouverture du PDF : {exc}",
        )

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
            if not decrypted:
                return PdfExtractionResult(
                    status=STATUS_ERROR,
                    text_extracted=False,
                    needs_ocr=False,
                    error_message=(
                        "Ce PDF est protégé par un mot de passe et ne peut pas être "
                        "traité automatiquement."
                    ),
                )
        except Exception:
            return PdfExtractionResult(
                status=STATUS_ERROR,
                text_extracted=False,
                needs_ocr=False,
                error_message="Ce PDF est chiffré et son contenu ne peut pas être déverrouillé.",
            )

    try:
        total_pages = len(reader.pages)
    except FileNotDecryptedError:
        return PdfExtractionResult(
            status=STATUS_ERROR,
            text_extracted=False,
            needs_ocr=False,
            error_message="Ce PDF est protégé par mot de passe et ne peut pas être lu.",
        )
    except Exception as exc:
        return PdfExtractionResult(
            status=STATUS_ERROR,
            text_extracted=False,
            needs_ocr=False,
            error_message=f"Impossible de parcourir les pages du PDF : {exc}",
        )

    if total_pages == 0:
        return PdfExtractionResult(
            status=STATUS_ERROR,
            text_extracted=False,
            needs_ocr=False,
            page_count=0,
            error_message="Ce fichier PDF ne contient aucune page.",
        )

    # Passe 1 : Extraction directe de la couche texte avec pypdf (sans OCR)
    extracted_pages: list[ExtractedPage] = []
    pages_needing_ocr: list[int] = []
    pages_with_images = 0

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except FileNotDecryptedError:
            return PdfExtractionResult(
                status=STATUS_ERROR,
                text_extracted=False,
                needs_ocr=False,
                page_count=total_pages,
                error_message="Ce PDF est protégé par mot de passe et ne peut pas être lu.",
            )
        except Exception:
            raw_text = ""

        cleaned = _clean_page_text(raw_text)
        alnum_count = _count_alnum(cleaned)
        has_images = _page_has_images(page)

        if has_images:
            pages_with_images += 1

        if alnum_count >= MIN_PAGE_ALNUM_CHARS:
            method = "text"
        else:
            method = "none"
            pages_needing_ocr.append(page_num)

        extracted_pages.append(
            ExtractedPage(
                page_number=page_num,
                text=cleaned,
                char_count=len(cleaned),
                alnum_count=alnum_count,
                has_images=has_images,
                extraction_method=method,
            )
        )

    # Passe 2 : OCR sélectif UNIQUEMENT sur les pages sans texte suffisant
    ocr_pages: list[int] = []
    ocr_engine_used: str | None = None
    ocr_fatal_error: str | None = None

    if enable_ocr and pages_needing_ocr:
        ocr_result = ocr_pdf_pages(pdf_path=pdf_path, page_numbers=pages_needing_ocr)
        ocr_engine_used = ocr_result.engine_label
        ocr_fatal_error = ocr_result.fatal_error

        if ocr_result.success and ocr_result.page_texts:
            for page_obj in extracted_pages:
                if page_obj.page_number in ocr_result.page_texts:
                    ocr_cleaned = _clean_page_text(ocr_result.page_texts[page_obj.page_number])
                    ocr_alnum = _count_alnum(ocr_cleaned)
                    if ocr_alnum >= MIN_PAGE_ALNUM_CHARS:
                        page_obj.text = ocr_cleaned
                        page_obj.char_count = len(ocr_cleaned)
                        page_obj.alnum_count = ocr_alnum
                        page_obj.extraction_method = "ocr"
                        ocr_pages.append(page_obj.page_number)

    # Bilan consolidé après extraction texte + OCR sélectif
    text_pages_count = sum(1 for p in extracted_pages if p.extraction_method == "text")
    ocr_pages_count = sum(1 for p in extracted_pages if p.extraction_method == "ocr")
    readable_pages = text_pages_count + ocr_pages_count
    empty_pages = [p.page_number for p in extracted_pages if p.extraction_method == "none"]
    total_chars = sum(p.char_count for p in extracted_pages)
    total_alnum = sum(p.alnum_count for p in extracted_pages)
    ocr_applied = ocr_pages_count > 0

    # Règle stricte : jamais traité si aucun texte exploitable n'a pu être extrait
    if readable_pages == 0 or total_alnum < MIN_DOC_ALNUM_CHARS:
        if ocr_fatal_error:
            err_msg = f"Échec du traitement OCR : {ocr_fatal_error}"
            status = STATUS_OCR_REQUIRED if "indisponible" in ocr_fatal_error.lower() or "installez" in ocr_fatal_error.lower() else STATUS_ERROR
        else:
            detail = (
                "Aucune couche texte exploitable et la reconnaissance OCR n'a pas permis "
                "d'extraire de texte lisible (scan trop flou, page blanche ou image sans texte)."
                if enable_ocr
                else (
                    "Des images ont été détectées sans couche texte exploitable."
                    if pages_with_images > 0
                    else "Aucune couche texte exploitable n'a été détectée."
                )
            )
            err_msg = f"OCR requis : {detail}"
            status = STATUS_OCR_REQUIRED

        return PdfExtractionResult(
            status=status,
            text_extracted=False,
            needs_ocr=True,
            page_count=total_pages,
            extracted_pages_count=0,
            text_pages_count=0,
            ocr_pages_count=0,
            ocr_applied=False,
            ocr_engine_used=ocr_engine_used,
            ocr_pages=[],
            empty_pages=empty_pages,
            total_chars=total_chars,
            pages=extracted_pages,
            error_message=err_msg,
        )

    # Notes informatives claires sur le déroulement (OCR appliqué, pages blanches éventuelles)
    notes: list[str] = []
    if ocr_applied:
        notes.append(
            f"OCR appliqué sur {ocr_pages_count} page(s) (page(s) {_format_page_list(ocr_pages)}) "
            f"via {ocr_engine_used or 'moteur OCR'}."
        )
    if ocr_fatal_error and empty_pages:
        notes.append(
            f"OCR impossible sur page(s) {_format_page_list(empty_pages)} : {ocr_fatal_error}"
        )
    elif empty_pages:
        notes.append(
            f"{len(empty_pages)} page(s) sans texte exploitable (couverture, image ou page vide) : "
            f"page(s) {_format_page_list(empty_pages)}."
        )

    return PdfExtractionResult(
        status=STATUS_PROCESSED,
        text_extracted=True,
        needs_ocr=False,
        page_count=total_pages,
        extracted_pages_count=readable_pages,
        text_pages_count=text_pages_count,
        ocr_pages_count=ocr_pages_count,
        ocr_applied=ocr_applied,
        ocr_engine_used=ocr_engine_used if ocr_applied else None,
        ocr_pages=ocr_pages,
        empty_pages=empty_pages,
        total_chars=total_chars,
        pages=extracted_pages,
        error_message=None,
        processing_note=" ".join(notes) if notes else None,
    )
