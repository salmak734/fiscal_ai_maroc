"""Service de découpage en passages (chunking) pour préparer le RAG fiscal.

Objectifs :
- Organiser les textes extraits page par page en passages cohérents.
- Préserver strictement le nom du document, le numéro de page et les métadonnées
  (type, catégorie, année, statut juridique, nature de la source) sur chaque passage.
- Distinguer les **en-têtes/titres d'articles principaux** (en début de ligne :
  `Article 19.-`, `Article 19 bis.-`, `Article 19 :`, `Art. 19`, `المادة 19`)
  des **renvois secondaires** intégrés dans une phrase (*« visés à l'article 19 »*,
  *« prévus aux articles 4 et 8 »*, *« de l'article 101 »*).
- Conserver `article_hint` pour l'article principal et `referenced_articles` pour
  les articles secondaires cités dans le passage.
"""

from __future__ import annotations

import re

from services.pdf_service import ExtractedPage

DEFAULT_TARGET_CHUNK_SIZE = 900
DEFAULT_MAX_CHUNK_SIZE = 1150
DEFAULT_OVERLAP = 150

_ARTICLE_NUM_CORE = r"\d+(?:(?:\s+|-)(?i:bis|ter|quater)\b|\s+[A-Z]\b)?"

# En-tête ou titre d'article en début de ligne (ex. "Article 19.-", "Article 19 bis :", "Art. 101", "المادة 19")
_ARTICLE_HEADING_RE = re.compile(
    rf"(?m)^[ \t]*(?:[-•*●▪]\s*)?"
    rf"(?P<prefix>(?i:Article|Art\.?)|المادة)\s+"
    rf"(?P<num>{_ARTICLE_NUM_CORE})"
    rf"(?=[ \t]*(?:\.-|[:.\-—–\n]|$|\s+[A-ZÀ-Ý\u0600-\u06ff]))"
)

# Prépositions indiquant un renvoi interne dans une phrase plutôt qu'un titre d'article
_CROSS_REF_PREFIX_RE = re.compile(
    r"(?:à\s+l['’]|de\s+l['’]|d['’]|l['’]|aux|des|audit|dudit|vis[ée]s?\s+à\s+l['’]|"
    r"pr[ée]vus?\s+à\s+l['’]|pr[ée]vus?\s+aux|conform[ée]ment\s+à\s+l['’]|"
    r"en\s+vertu\s+de\s+l['’]|au\s+sens\s+de\s+l['’]|selon\s+l['’]|"
    r"under|of|in|pursuant\s+to|في|من|بموجب)\s*$",
    re.IGNORECASE,
)

# Toutes les mentions d'un article isolé (singulier)
_SINGLE_ARTICLE_RE = re.compile(
    rf"(?:\b(?P<prefix>(?i:Article|Art\.?))\s+|(?P<ar_prefix>المادة)\s+)"
    rf"(?P<num>{_ARTICLE_NUM_CORE})\b"
)

# Mentions plurielles (ex. "aux articles 4 et 8", "des articles 101, 102 et 106")
_PLURAL_ARTICLES_RE = re.compile(
    rf"\b(?i:articles?)\s+(?P<list>{_ARTICLE_NUM_CORE}(?:\s*(?:,|(?i:et|ou)|à|&|-)\s*{_ARTICLE_NUM_CORE})+)"
)

_NUM_ITEM_RE = re.compile(rf"\b({_ARTICLE_NUM_CORE})\b")


def _format_article_label(prefix: str, num: str) -> str:
    clean_num = re.sub(r"\s+", " ", num.strip())
    if "المادة" in prefix:
        return f"المادة {clean_num}"
    return f"Article {clean_num}"


def _extract_heading_article(text: str) -> str | None:
    """Détecte uniquement un véritable titre/en-tête d'article en début de ligne."""
    for match in _ARTICLE_HEADING_RE.finditer(text):
        # Vérifie que la fin de la ligne précédente n'est pas une préposition de renvoi
        # (ex. ligne coupée juste après "à l'\nArticle 19" dans un PDF)
        before_text = text[: match.start()].rstrip()
        if before_text:
            tail_context = before_text[-40:]
            if _CROSS_REF_PREFIX_RE.search(tail_context):
                continue
        return _format_article_label(match.group("prefix"), match.group("num"))
    return None


def _extract_referenced_articles(text: str, primary_article: str | None) -> list[str]:
    """Extrait les articles secondaires cités en renvoi dans le passage."""
    found: list[str] = []
    primary_norm = (primary_article or "").strip().lower()

    def _add(label: str) -> None:
        if label.lower() == primary_norm:
            return
        if label not in found:
            found.append(label)

    # 1. Mentions plurielles ("prévus aux articles 4 et 8")
    for plural_match in _PLURAL_ARTICLES_RE.finditer(text):
        for num_match in _NUM_ITEM_RE.finditer(plural_match.group("list")):
            _add(_format_article_label("Article", num_match.group(1)))

    # 2. Mentions singulières ("à l'article 19", "Art. 101", "المادة 19")
    for single_match in _SINGLE_ARTICLE_RE.finditer(text):
        prefix = single_match.group("ar_prefix") or single_match.group("prefix") or "Article"
        _add(_format_article_label(prefix, single_match.group("num")))

    return found


def detect_passage_articles(
    text: str, previous_hint: str | None = None
) -> tuple[str | None, list[str]]:
    """Retourne `(article_principal, articles_secondaires_cités)` pour un passage.

    Priorise strictement les en-têtes d'articles en début de ligne et évite
    de promouvoir les renvois internes (« visé à l'article X ») en article principal.
    """
    heading_article = _extract_heading_article(text)
    primary = heading_article or previous_hint
    referenced = _extract_referenced_articles(text, primary_article=primary)
    return primary, referenced


def _split_paragraphs(page_text: str) -> list[str]:
    """Découpe une page en paragraphes cohérents en séparant avant les titres d'articles."""
    # Force une séparation uniquement avant un véritable en-tête d'article en début de ligne
    prepared = _ARTICLE_HEADING_RE.sub(lambda m: "\n\n" + m.group(0).lstrip(), page_text)
    raw_blocks = re.split(r"\n\s*\n", prepared)
    return [block.strip() for block in raw_blocks if block.strip()]


def _split_long_block(block: str, max_size: int, overlap: int) -> list[str]:
    """Découpe un paragraphe trop long sur des limites de phrases avec recouvrement."""
    if len(block) <= max_size:
        return [block]

    sentences = re.split(r"(?<=[.!?;:])\s+", block)
    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_size:
            if current:
                pieces.append(current.strip())
                current = ""
            words = sentence.split(" ")
            part = ""
            for word in words:
                candidate = f"{part} {word}".strip()
                if len(candidate) > max_size and part:
                    pieces.append(part.strip())
                    tail = part[-overlap:].strip() if overlap > 0 else ""
                    part = f"{tail} {word}".strip() if tail else word
                else:
                    part = candidate
            if part:
                current = part
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_size:
            current = candidate
        else:
            if current:
                pieces.append(current.strip())
                tail = current[-overlap:].strip() if overlap > 0 else ""
                current = f"{tail} {sentence}".strip() if tail else sentence
            else:
                current = sentence

    if current.strip():
        pieces.append(current.strip())

    return pieces


def build_rag_chunks(
    doc_meta: dict,
    pages: list[ExtractedPage],
    target_size: int = DEFAULT_TARGET_CHUNK_SIZE,
    max_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[dict]:
    """Construit la liste ordonnée des passages structurés prêts pour le RAG."""
    chunks: list[dict] = []
    current_article_hint: str | None = None
    global_index = 0

    for page in pages:
        if not page.text or page.alnum_count < 15:
            continue

        paragraphs = _split_paragraphs(page.text)
        page_buffer = ""
        page_chunk_num = 0

        def flush_buffer() -> None:
            nonlocal page_buffer, page_chunk_num, global_index, current_article_hint
            cleaned = page_buffer.strip()
            if not cleaned:
                page_buffer = ""
                return

            primary_article, referenced = detect_passage_articles(cleaned, current_article_hint)
            if primary_article:
                current_article_hint = primary_article

            page_chunk_num += 1
            global_index += 1
            chunks.append(
                {
                    "chunk_id": f"{doc_meta['id']}_p{page.page_number:03d}_c{page_chunk_num:02d}",
                    "chunk_index": global_index,
                    "document_id": doc_meta["id"],
                    "document_name": doc_meta["name"],
                    "document_type": doc_meta["type"],
                    "category": doc_meta["category"],
                    "source_nature": doc_meta.get("source_nature", "Officiel"),
                    "legal_status": doc_meta.get("legal_status", "En vigueur"),
                    "year": int(doc_meta["year"]),
                    "page_number": page.page_number,
                    "extraction_method": page.extraction_method,
                    "article_hint": current_article_hint or "Non précisé",
                    "referenced_articles": ", ".join(referenced),
                    "char_count": len(cleaned),
                    "text": cleaned,
                }
            )
            page_buffer = ""

        for paragraph in paragraphs:
            sub_blocks = _split_long_block(paragraph, max_size=max_size, overlap=overlap)
            for block in sub_blocks:
                # Si un nouveau titre d'article commence, clôt le passage précédent s'il est consistant
                starts_new_article = bool(_ARTICLE_HEADING_RE.match(block))
                if starts_new_article and len(page_buffer) >= target_size // 3:
                    flush_buffer()

                candidate = f"{page_buffer}\n\n{block}".strip() if page_buffer else block
                if len(candidate) <= target_size or not page_buffer:
                    page_buffer = candidate
                else:
                    flush_buffer()
                    page_buffer = block

        flush_buffer()

    return chunks
