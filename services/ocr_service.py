"""Service OCR pour les pages PDF scannées (Français et Anglais).

Architecture hybride fiable sous Windows + Python 3.15.2 :
1. Rendu haute résolution uniquement des pages demandées via `pypdfium2`
   (sans dépendance externe Poppler).
2. Moteur prioritaire : **Tesseract OCR** (`pytesseract`, langues `fra+eng`)
   dès que `tesseract.exe` est installé sur le poste.
3. Moteur de secours automatique sous Windows : **OCR natif Windows**
   (`Windows.Media.Ocr`, packs `fr-FR` et `en-US` intégrés à Windows 10/11),
   permettant une reconnaissance immédiate en français et en anglais sans
   installation externe obligatoire.
4. Gestion claire des erreurs et dépendances manquantes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

from PIL import Image
import pypdfium2 as pdfium
import pytesseract

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_TESSDATA_DIR = PROJECT_ROOT / "data" / "tessdata"

DEFAULT_OCR_DPI = 250

_WINDOWS_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)

_FRENCH_ACCENTS_RE = re.compile(r"[éèêëàâäîïôöùûüçÉÈÊËÀÂÄÎÏÔÖÙÛÜÇ]")
_ENGLISH_MARKERS = {
    "the",
    "and",
    "with",
    "from",
    "that",
    "this",
    "shall",
    "under",
    "company",
    "tax",
    "income",
    "rate",
    "section",
    "subject",
    "payable",
    "morocco",
    "corporate",
    "value",
    "added",
}
_FRENCH_MARKERS = {
    "les",
    "des",
    "une",
    "pour",
    "dans",
    "avec",
    "sont",
    "impot",
    "impôt",
    "societes",
    "sociétés",
    "taux",
    "article",
    "maroc",
    "taxe",
    "valeur",
    "ajoutee",
    "ajoutée",
    "fiscal",
    "fiscale",
    "deduction",
    "déduction",
}

_CACHED_WINDOWS_LANGS: list[str] | None = None


@dataclass
class OcrEngineStatus:
    """État de disponibilité du moteur OCR sur le poste."""

    available: bool
    engine_id: str  # "tesseract" | "windows_ocr" | "none"
    engine_label: str
    languages: list[str] = field(default_factory=list)
    detail: str = ""
    tesseract_installed: bool = False
    tesseract_path: str | None = None


@dataclass
class OcrBatchResult:
    """Résultat de l'OCR appliqué à un ensemble ciblé de pages d'un PDF."""

    success: bool
    engine_label: str | None = None
    page_texts: dict[int, str] = field(default_factory=dict)
    page_errors: dict[int, str] = field(default_factory=dict)
    fatal_error: str | None = None


def find_tesseract_executable() -> str | None:
    """Recherche l'exécutable Tesseract OCR dans PATH ou les dossiers Windows standards."""
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    from_path = shutil.which("tesseract")
    if from_path:
        return from_path

    candidates = list(_WINDOWS_TESSERACT_CANDIDATES)
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
        candidates.append(Path(local_app_data) / "Tesseract-OCR" / "tesseract.exe")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


def _get_tesseract_languages(tesseract_cmd: str) -> tuple[list[str], str]:
    """Retourne les langues installées pour Tesseract ainsi que le paramètre tessdata."""
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    extra_config = ""
    if LOCAL_TESSDATA_DIR.exists() and any(LOCAL_TESSDATA_DIR.glob("*.traineddata")):
        extra_config = f'--tessdata-dir "{LOCAL_TESSDATA_DIR}"'

    try:
        langs = pytesseract.get_languages(config=extra_config)
    except Exception:
        langs = []

    return langs, extra_config


def _get_windows_ocr_languages(force_refresh: bool = False) -> list[str]:
    """Détecte les langues disponibles dans le moteur OCR natif de Windows."""
    global _CACHED_WINDOWS_LANGS
    if _CACHED_WINDOWS_LANGS is not None and not force_refresh:
        return list(_CACHED_WINDOWS_LANGS)

    if platform.system() != "Windows":
        _CACHED_WINDOWS_LANGS = []
        return []

    ps_script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null; "
        "$langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | "
        "ForEach-Object { $_.LanguageTag }; "
        "ConvertTo-Json -InputObject @($langs) -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=12,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip())
            if isinstance(parsed, list):
                _CACHED_WINDOWS_LANGS = [str(item) for item in parsed if item]
                return list(_CACHED_WINDOWS_LANGS)
    except Exception:
        pass

    _CACHED_WINDOWS_LANGS = []
    return []


def get_ocr_engine_status() -> OcrEngineStatus:
    """Détecte le meilleur moteur OCR disponible (Tesseract en priorité, puis Windows OCR)."""
    tesseract_cmd = find_tesseract_executable()
    if tesseract_cmd:
        langs, _ = _get_tesseract_languages(tesseract_cmd)
        selected = [code for code in ("fra", "eng") if code in langs]
        if not selected:
            selected = ["eng"] if "eng" in langs else (langs[:1] if langs else ["eng"])

        lang_str = "+".join(selected)
        missing_fr = "fra" not in langs
        detail = (
            "Tesseract OCR est actif. Attention : le pack français (fra.traineddata) "
            "n'est pas installé ; seuls les caractères des langues disponibles seront reconnus."
            if missing_fr
            else "Tesseract OCR est prêt avec prise en charge du français et de l'anglais."
        )
        return OcrEngineStatus(
            available=True,
            engine_id="tesseract",
            engine_label=f"Tesseract OCR ({lang_str})",
            languages=selected,
            detail=detail,
            tesseract_installed=True,
            tesseract_path=tesseract_cmd,
        )

    win_langs = _get_windows_ocr_languages()
    fr_lang = next((lang for lang in win_langs if lang.lower().startswith("fr")), None)
    en_lang = next((lang for lang in win_langs if lang.lower().startswith("en")), None)
    usable = [lang for lang in (fr_lang, en_lang) if lang]

    if usable:
        return OcrEngineStatus(
            available=True,
            engine_id="windows_ocr",
            engine_label=f"OCR natif Windows ({' / '.join(usable)})",
            languages=usable,
            detail=(
                "OCR opérationnel immédiatement via le moteur natif Windows "
                "(Tesseract OCR n'est pas installé, mais sera utilisé automatiquement "
                "dès son installation)."
            ),
            tesseract_installed=False,
            tesseract_path=None,
        )

    return OcrEngineStatus(
        available=False,
        engine_id="none",
        engine_label="Aucun moteur OCR disponible",
        languages=[],
        detail=(
            "Aucun moteur OCR n'est disponible sur ce poste. Installez Tesseract OCR "
            "pour Windows (avec les langues français `fra` et anglais `eng`) afin de lire "
            "les PDF scannés."
        ),
        tesseract_installed=False,
        tesseract_path=None,
    )


def _render_pdf_pages(
    pdf_path: Path,
    page_numbers: list[int],
    dpi: int = DEFAULT_OCR_DPI,
) -> tuple[dict[int, Image.Image], dict[int, str]]:
    """Rend uniquement les pages PDF ciblées (numéros 1-indexés) en images PIL."""
    images: dict[int, Image.Image] = {}
    errors: dict[int, str] = {}
    scale = dpi / 72.0

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(pdf_doc)
        for page_num in page_numbers:
            if page_num < 1 or page_num > total_pages:
                errors[page_num] = f"Numéro de page hors limites ({page_num}/{total_pages})."
                continue
            try:
                page = pdf_doc[page_num - 1]
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                if pil_img.mode not in ("RGB", "L"):
                    pil_img = pil_img.convert("RGB")
                # Plafonne les dimensions extrêmes sans altérer la netteté du texte
                if max(pil_img.size) > 4000:
                    pil_img.thumbnail((4000, 4000), Image.Resampling.LANCZOS)
                images[page_num] = pil_img
                bitmap.close()
                page.close()
            except Exception as exc:
                errors[page_num] = f"Erreur de rendu de la page {page_num} : {exc}"
    finally:
        pdf_doc.close()

    return images, errors


def _ocr_with_tesseract(
    page_images: dict[int, Image.Image],
    tesseract_cmd: str,
) -> tuple[dict[int, str], dict[int, str], str]:
    """Exécute Tesseract OCR (français + anglais) sur les pages rendues."""
    langs, extra_config = _get_tesseract_languages(tesseract_cmd)
    chosen = [code for code in ("fra", "eng") if code in langs]
    lang_param = "+".join(chosen) if chosen else "eng"
    config = f"--psm 3 {extra_config}".strip()

    texts: dict[int, str] = {}
    errors: dict[int, str] = {}
    for page_num, image in page_images.items():
        try:
            recognized = pytesseract.image_to_string(
                image,
                lang=lang_param,
                config=config,
            )
            texts[page_num] = recognized or ""
        except Exception as exc:
            errors[page_num] = f"Échec Tesseract page {page_num} : {exc}"

    return texts, errors, f"Tesseract OCR ({lang_param})"


def _looks_predominantly_english(text: str) -> bool:
    """Détermine si un texte reconnu est majoritairement anglophone."""
    if _FRENCH_ACCENTS_RE.search(text):
        return False
    words = re.findall(r"[A-Za-zÀ-ÿ]+", text.lower())
    if not words:
        return False
    en_hits = sum(1 for w in words if w in _ENGLISH_MARKERS)
    fr_hits = sum(1 for w in words if w in _FRENCH_MARKERS)
    return en_hits >= 2 and en_hits > fr_hits


def _run_windows_ocr_batch(
    png_map: dict[int, Path],
    language_tag: str,
) -> tuple[dict[int, str], str | None]:
    """Exécute Windows.Media.Ocr sur un lot de PNG en un seul processus PowerShell."""
    if not png_map:
        return {}, None

    manifest_items = [
        {"page": page_num, "path": str(path)}
        for page_num, path in sorted(png_map.items())
    ]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as tmp_manifest:
        json.dump(manifest_items, tmp_manifest, ensure_ascii=False)
        manifest_path = Path(tmp_manifest.name)

    ps_script = f"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]

function Await-WinRT($WinRtTask, $ResultType) {{
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}

$lang = New-Object Windows.Globalization.Language("{language_tag}")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {{
    Write-Output ('{{"error":"Langue OCR Windows indisponible : {language_tag}"}}')
    exit 0
}}

$items = Get-Content -LiteralPath "{manifest_path}" -Raw -Encoding UTF8 | ConvertFrom-Json
$results = @{{}}
$errors = @{{}}

foreach ($item in $items) {{
    $pageKey = [string]$item.page
    $fs = $null
    $stream = $null
    try {{
        $fs = [System.IO.File]::OpenRead($item.path)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocrResult = Await-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $lines = @()
        foreach ($line in $ocrResult.Lines) {{
            $lines += $line.Text
        }}
        $results[$pageKey] = ($lines -join "`n")
    }} catch {{
        $results[$pageKey] = ""
        $errors[$pageKey] = $_.Exception.Message
    }} finally {{
        if ($null -ne $stream) {{ $stream.Dispose() }}
        if ($null -ne $fs) {{ $fs.Dispose() }}
    }}
}}

ConvertTo-Json -InputObject @{{ "results" = $results; "errors" = $errors }} -Depth 4 -Compress
"""

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=max(30, 15 * len(png_map)),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {}, "Délai dépassé lors de la reconnaissance OCR Windows."
    except Exception as exc:
        return {}, f"Impossible de lancer le moteur OCR Windows : {exc}"
    finally:
        manifest_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return {}, f"Erreur du moteur OCR Windows : {err[:220]}"

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return {}, "Le moteur OCR Windows n'a renvoyé aucune donnée."

    try:
        # Récupère la dernière ligne JSON si PowerShell a émis un avertissement avant
        json_line = raw_out.splitlines()[-1]
        data = json.loads(json_line)
    except Exception:
        return {}, "Réponse illisible du moteur OCR Windows."

    if data.get("error"):
        return {}, str(data["error"])

    parsed_results: dict[int, str] = {}
    for page_key, txt in (data.get("results") or {}).items():
        parsed_results[int(page_key)] = str(txt or "")
    return parsed_results, None


def _ocr_with_windows(
    page_images: dict[int, Image.Image],
    available_langs: list[str],
) -> tuple[dict[int, str], dict[int, str], str, str | None]:
    """Applique l'OCR natif Windows avec prise en charge automatique FR + EN."""
    fr_lang = next((lang for lang in available_langs if lang.lower().startswith("fr")), None)
    en_lang = next((lang for lang in available_langs if lang.lower().startswith("en")), None)
    primary_lang = fr_lang or en_lang or available_langs[0]

    with tempfile.TemporaryDirectory(prefix="fiscal_ai_ocr_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        png_map: dict[int, Path] = {}
        for page_num, img in page_images.items():
            png_file = tmp_path / f"page_{page_num:04d}.png"
            img.save(str(png_file), format="PNG")
            png_map[page_num] = png_file

        texts, fatal_err = _run_windows_ocr_batch(png_map, primary_lang)
        if fatal_err:
            return {}, {}, f"OCR natif Windows ({primary_lang})", fatal_err

        # Si le français et l'anglais sont disponibles, affine en anglais les pages anglophones
        if fr_lang and en_lang:
            english_pages = {
                page_num: png_map[page_num]
                for page_num, txt in texts.items()
                if _looks_predominantly_english(txt)
            }
            if english_pages:
                en_texts, en_err = _run_windows_ocr_batch(english_pages, en_lang)
                if not en_err:
                    for page_num, en_txt in en_texts.items():
                        if len(en_txt.strip()) >= len(texts.get(page_num, "").strip()) * 0.8:
                            texts[page_num] = en_txt

    used_langs = " / ".join([lang for lang in (fr_lang, en_lang) if lang]) or primary_lang
    return texts, {}, f"OCR natif Windows ({used_langs})", None


def ocr_pdf_pages(
    pdf_path: Path,
    page_numbers: list[int],
    dpi: int = DEFAULT_OCR_DPI,
) -> OcrBatchResult:
    """Applique l'OCR uniquement sur la liste de pages fournie (numéros 1-indexés)."""
    if not page_numbers:
        return OcrBatchResult(success=True, engine_label=None)

    status = get_ocr_engine_status()
    if not status.available:
        return OcrBatchResult(
            success=False,
            engine_label=None,
            fatal_error=status.detail,
        )

    try:
        page_images, render_errors = _render_pdf_pages(pdf_path, page_numbers, dpi=dpi)
    except Exception as exc:
        return OcrBatchResult(
            success=False,
            engine_label=status.engine_label,
            fatal_error=f"Impossible de convertir les pages PDF en images pour l'OCR : {exc}",
        )

    if not page_images:
        first_err = next(iter(render_errors.values()), "Aucune page n'a pu être rendue en image.")
        return OcrBatchResult(
            success=False,
            engine_label=status.engine_label,
            page_errors=render_errors,
            fatal_error=first_err,
        )

    if status.engine_id == "tesseract" and status.tesseract_path:
        texts, ocr_errors, used_label = _ocr_with_tesseract(page_images, status.tesseract_path)
        all_errors = {**render_errors, **ocr_errors}
        return OcrBatchResult(
            success=len(texts) > 0,
            engine_label=used_label,
            page_texts=texts,
            page_errors=all_errors,
            fatal_error=None if texts else "L'exécution de Tesseract OCR a échoué.",
        )

    texts, ocr_errors, used_label, fatal_err = _ocr_with_windows(page_images, status.languages)
    all_errors = {**render_errors, **ocr_errors}
    if fatal_err:
        return OcrBatchResult(
            success=False,
            engine_label=used_label,
            page_errors=all_errors,
            fatal_error=fatal_err,
        )

    return OcrBatchResult(
        success=True,
        engine_label=used_label,
        page_texts=texts,
        page_errors=all_errors,
        fatal_error=None,
    )
