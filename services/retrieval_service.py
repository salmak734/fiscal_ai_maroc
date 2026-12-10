"""Module de recherche documentaire RAG avancé pour Fiscal AI (Fiscalité marocaine).

Fonctionnalités clés :
- Normalisation et expansion multilingue (FR / AR / EN) des acronymes et notions
  fiscales marocaines (`IS`, `IR`, `TVA`, `RAS`, `CGI`, `LF`, `DGI`, `CGNC`).
- Recherche multi-requêtes intelligente pour les questions comparatives ou
  multi-thèmes (ex. « différence entre l'IS et l'IR », « conditions et exclusions TVA »).
- Continuité d'articles multi-pages : rattache automatiquement les passages contigus
  d'un même article (ex. Article 19 du CGI 2026 p. 48 → p. 51) en s'arrêtant
  strictement avant l'article suivant et en filtrant les notes de bas de page pures.
- Hiérarchie juridique marocaine à 5 niveaux (CGI 2026 > LF / NC 737 > Doctrine
  courante > CGNC > Doctrine historique 2011 / Archive).
- Déduplication intelligente, élagage anti-bruit et calibration E5 (`min_score=0.45`).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import unicodedata

from services.document_service import (
    AUTHORITY_LABELS,
    DEFAULT_LEGAL_STATUS,
    DEFAULT_SOURCE_NATURE,
    build_short_citation_label,
    compute_legal_authority,
    load_documents,
    resolve_document_path,
)
from services.vector_service import (
    _compute_lexical_score,
    _extract_all_article_numbers,
    _extract_query_terms,
    _is_footnote_only_chunk,
    _normalize_article_number,
    get_vector_store_status,
    search_passages,
)

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.45
DUPLICATE_JACCARD_THRESHOLD = 0.68
MAX_CONTINUITY_CHARS = 3400
MAX_CONTINUITY_PAGES = 4

# Cache mémoire léger des séquences de passages par document (`processed/<doc_id>.json`)
_PROCESSED_CHUNKS_CACHE: dict[str, tuple[float, list[dict], dict[str, int]]] = {}

_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_FRENCH_ACCENTS_RE = re.compile(r"[éèêëàâäîïôöùûüçÉÈÊËÀÂÄÎÏÔÖÙÛÜÇ]")
_ENGLISH_CUES = {
    "what", "which", "how", "when", "where", "does", "are", "the", "and",
    "corporate", "income", "tax", "rates", "rate", "morocco", "moroccan",
    "deduction", "vat", "audit", "return", "company", "companies", "withholding",
    "difference", "between", "threshold", "conditions", "exemptions",
}
_FRENCH_CUES = {
    "quel", "quelle", "quels", "quelles", "comment", "combien", "impot",
    "societes", "taux", "tva", "maroc", "deduction", "fiscal", "fiscale",
    "article", "delai", "controle", "verification", "revenu", "exoneration",
    "difference", "regime", "seuil", "condition", "cotisation",
}

_FOLLOWUP_START_RE = re.compile(
    r"^(?:et\b|mais\b|qu['’]en\s+est|quel(?:le)?s?\s+(?:est|sont)\s+(?:le|la|les)\s+"
    r"(?:taux|d[ée]lais?|conditions?|sanctions?|pi[èe]ces?|justificatifs?|montants?)|"
    r"pour\s+les\b|dans\s+ce\s+cas|en\s+cas\s+de|what\s+about|and\s+|وما\b|وماذا\b)",
    re.IGNORECASE,
)

_HISTORICAL_YEAR_RE = re.compile(r"\b(200[7-9]|201[0-9]|202[0-3])\b")
_ARTICLE_HEADING_START_RE = re.compile(
    r"(?:^|\n|\s{2,})(?:\d+\s+CODE\s+G[ÉE]N[ÉE]RAL\s+DES\s+IMP[ÔO]TS\s+)?"
    r"(?:Article|Art\.?)\s+(\d+(?:\s*(?:bis|ter|quater))?)\s*(?:\.-|\.\s*-|:|-|–|—)",
    re.IGNORECASE,
)
_RUNNING_HEADER_RE = re.compile(
    r"^\s*\d{1,4}\s+CODE\s+G[ÉE]N[ÉE]RAL\s+DES\s+IMP[ÔO]TS\s*",
    re.IGNORECASE,
)

# Normalisation des sigles et équivalents fiscaux marocains (FR / AR / EN)
_ACRONYM_EXPANSIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bI\.?S\.?\b", re.IGNORECASE), "impôt sur les sociétés"),
    (re.compile(r"\bI\.?R\.?\b", re.IGNORECASE), "impôt sur le revenu"),
    (re.compile(r"\bT\.?V\.?A\.?\b", re.IGNORECASE), "taxe sur la valeur ajoutée"),
    (re.compile(r"\bR\.?A\.?S\.?\b", re.IGNORECASE), "retenue à la source"),
    (re.compile(r"\bC\.?G\.?I\.?\b", re.IGNORECASE), "Code Général des Impôts"),
    (re.compile(r"\bL\.?F\.?\b", re.IGNORECASE), "Loi de Finances"),
    (re.compile(r"\bD\.?G\.?I\.?\b", re.IGNORECASE), "Direction Générale des Impôts"),
    (re.compile(r"\bC\.?G\.?N\.?C\.?\b", re.IGNORECASE), "Code Général de la Normalisation Comptable"),
    (re.compile(r"\bC\.?F\.?C\.?\b", re.IGNORECASE), "Casablanca Finance City"),
    (re.compile(r"\bZ\.?A\.?I\.?\b", re.IGNORECASE), "zones d'accélération industrielle"),
    (re.compile(r"\bC\.?P\.?U\.?\b", re.IGNORECASE), "contribution professionnelle unique"),
    # Équivalents anglais
    (re.compile(r"\bcorporate\s+income\s+tax\b|\bCIT\b", re.IGNORECASE), "impôt sur les sociétés"),
    (re.compile(r"\bpersonal\s+income\s+tax\b|\bPIT\b", re.IGNORECASE), "impôt sur le revenu"),
    (re.compile(r"\bVAT\b|\bvalue\s+added\s+tax\b", re.IGNORECASE), "taxe sur la valeur ajoutée"),
    (re.compile(r"\bwithholding\s+tax\b", re.IGNORECASE), "retenue à la source"),
    (re.compile(r"\btax\s+audit\b", re.IGNORECASE), "vérification de comptabilité contrôle fiscal"),
    # Équivalents arabes
    (re.compile(r"الضريبة\s+على\s+الشركات"), "impôt sur les sociétés"),
    (re.compile(r"الضريبة\s+على\s+الدخل"), "impôt sur le revenu"),
    (re.compile(r"الضريبة\s+على\s+القيمة\s+المضافة"), "taxe sur la valeur ajoutée"),
    (re.compile(r"الاقتطاع\s+(?:في|من)\s+المنبع"), "retenue à la source"),
    (re.compile(r"المدونة\s+العامة\s+للضرائب"), "Code Général des Impôts"),
    (re.compile(r"قانون\s+المالية"), "Loi de Finances"),
    (re.compile(r"الحد\s+الأدنى\s+للضريبة"), "cotisation minimale"),
    (re.compile(r"المراقبة\s+الجبائية|فحص\s+المحاسبة"), "vérification de comptabilité contrôle fiscal"),
    (re.compile(r"التقادم"), "délai de prescription"),
]


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _is_cross_lingual_query(query: str) -> bool:
    """Détecte si la question est formulée en arabe ou en anglais (corpus majoritairement FR)."""
    if _ARABIC_RE.search(query):
        return True
    if _FRENCH_ACCENTS_RE.search(query):
        return False
    tokens = set(re.findall(r"[a-z]{2,}", query.lower()))
    en_hits = len(tokens & _ENGLISH_CUES)
    fr_hits = len(tokens & _FRENCH_CUES)
    return en_hits >= 2 and en_hits > fr_hits


def _expand_acronyms(query: str) -> str:
    """Développe les sigles fiscaux marocains (FR/AR/EN) sans altérer la question initiale."""
    additions: list[str] = []
    lowered_norm = _strip_accents(query.lower())
    for pattern, expansion in _ACRONYM_EXPANSIONS:
        if pattern.search(query):
            exp_norm = _strip_accents(expansion.lower())
            if exp_norm not in lowered_norm and expansion not in additions:
                additions.append(expansion)
    if not additions:
        return query
    return f"{query} ({', '.join(additions)})"


def _plan_fiscal_subqueries(
    original_query: str,
    expanded_query: str,
    explicit_articles: list[str],
) -> tuple[list[dict], bool]:
    """Construit un plan de recherche ciblé (simple ou multi-requêtes pour cas comparatifs).

    Retourne `(subqueries, is_multi_topic)` où chaque entrée contient :
    `{"label": str, "query": str, "article_hint": str | None}`.
    """
    norm = _strip_accents(expanded_query.lower())
    raw_lower = original_query.lower()

    has_is = bool(
        re.search(r"\bimpot\s+sur\s+les\s+societes\b|\bi\.?s\.?\b", norm)
        or "الضريبة على الشركات" in original_query
    )
    has_ir = bool(
        re.search(r"\bimpot\s+sur\s+le\s+revenu\b|\bi\.?r\.?\b", norm)
        or "الضريبة على الدخل" in original_query
    )
    has_tva = bool(
        re.search(r"\btaxe\s+sur\s+la\s+valeur\s+ajoutee\b|\bt\.?v\.?a\.?\b|\bvat\b", norm)
        or "القيمة المضافة" in original_query
    )
    has_rate_cue = bool(
        re.search(
            r"\btaux\b|\bbareme\b|\bseuil|\btranche|\brate|\brates|\bpercent|%|أسعار|نسب|معدل|سعر",
            norm + " " + raw_lower,
        )
    )
    has_deduct_cue = bool(
        re.search(
            r"\bdeduct|\bdeduir|\bexclu|\bprorata|\bjustificatif|\bcondition|خصم|الاسترجاع",
            norm + " " + raw_lower,
        )
    )
    has_audit_cue = bool(
        re.search(
            r"\bverific|\bcontrole\s+fiscal|\bprescri|\bdelai\s+de\s+reprise|\baudit|تقادم|مراقبة|فحص",
            norm + " " + raw_lower,
        )
    )
    has_cm_cue = bool(re.search(r"\bcotisation\s+minimale\b|الحد\s+الأدنى", norm + " " + raw_lower))
    has_compare_cue = bool(
        re.search(
            r"\bdifference|\bcompar|\bdistingu|\bversus\b|\bvs\b|\bentre\b.*\bet\b|الفرق|مقارنة",
            norm + " " + raw_lower,
        )
    )
    has_charge_cue = bool(
        re.search(r"\bcharge|\bamortissement|\bprovision|\bresultat\s+fiscal", norm)
    )
    has_refund_cue = bool(re.search(r"\bremboursement|\bcredit\s+de\s+(?:tva|taxe)", norm))
    has_scope_cue = bool(
        re.search(
            r"\bchamp\s+d|\bpersonnes?\s+imposables?|\bregime|\bentreprise|\bsociete|\bobligatoire|\boption",
            norm,
        )
    )

    plan: list[dict] = [{"label": "primary", "query": expanded_query, "article_hint": None}]
    added_queries: set[str] = {expanded_query.lower()}

    def _add(label: str, q: str, art: str | None = None) -> None:
        key = f"{art or ''}|{q.lower()}"
        if key not in added_queries:
            added_queries.add(key)
            plan.append({"label": label, "query": q, "article_hint": art})

    # 1. Question comparative IS vs IR (recherche séparée sur chaque impôt)
    if has_is and has_ir and (has_compare_cue or has_scope_cue):
        _add(
            "is_scope",
            "Article 2 personnes imposables impôt sur les sociétés champ d'application sociétés",
            "2",
        )
        _add(
            "is_rates",
            "Article 19 taux d'imposition impôt sur les sociétés taux normal 20% 35% 40%",
            "19",
        )
        _add(
            "ir_scope",
            "Article 22 revenus et profits imposables impôt sur le revenu personnes physiques Article 30 revenus professionnels",
            "22",
        )
        _add(
            "ir_rates",
            "Article 73 taux de l'impôt sur le revenu barème progressif tranches",
            "73",
        )
        return plan, True

    # 2. Taux / barème IS
    if has_is and has_rate_cue and "19" not in explicit_articles:
        _add(
            "is_rates",
            "Article 19 taux d'imposition impôt sur les sociétés taux normal bénéfice net 20% 35% 40%",
            "19",
        )

    # 3. TVA : déduction, conditions et exclusions
    if has_tva and has_deduct_cue:
        if "101" not in explicit_articles:
            _add(
                "tva_deduction",
                "Article 101 règle générale droit à déduction taxe sur la valeur ajoutée conditions justificatifs",
                "101",
            )
        if "106" not in explicit_articles:
            _add(
                "tva_exclusions",
                "Article 106 opérations exclues du droit à déduction taxe sur la valeur ajoutée",
                "106",
            )

    if has_tva and has_refund_cue and "103" not in explicit_articles:
        _add(
            "tva_refund",
            "Article 103 remboursement crédit de taxe sur la valeur ajoutée",
            "103",
        )

    # 4. IR : taux / barème / retenues
    if has_ir and has_rate_cue and "73" not in explicit_articles:
        _add(
            "ir_rates",
            "Article 73 taux de l'impôt sur le revenu barème progressif retenue à la source",
            "73",
        )

    # 5. Contrôle fiscal : vérification de comptabilité + délais de prescription
    if has_audit_cue:
        if "212" not in explicit_articles and re.search(r"verific|controle|avis|audit|فحص|مراقبة", norm + " " + raw_lower):
            _add(
                "audit_verification",
                "Article 212 vérification de comptabilité avis de vérification délais contrôle fiscal",
                "212",
            )
        if "232" not in explicit_articles and re.search(r"prescri|delai|reprise|تقادم", norm + " " + raw_lower):
            _add(
                "audit_prescription",
                "Article 232 délai de prescription droit de reprise administration fiscale",
                "232",
            )

    # 6. Cotisation minimale
    if has_cm_cue and "144" not in explicit_articles:
        _add(
            "cotisation_minimale",
            "Article 144 cotisation minimale taux base de calcul exonération impôt sur les sociétés",
            "144",
        )

    # 7. Charges déductibles / non déductibles IS
    if has_is and has_charge_cue and "10" not in explicit_articles:
        _add(
            "is_charges",
            "Article 10 charges déductibles résultat fiscal impôt sur les sociétés amortissements provisions",
            "10",
        )
        if "11" not in explicit_articles:
            _add(
                "is_non_deductibles",
                "Article 11 charges non déductibles impôt sur les sociétés",
                "11",
            )

    is_multi_topic = len(plan) > 2 or has_compare_cue or len(explicit_articles) >= 2
    return plan[:4], is_multi_topic


def _build_effective_query(
    query: str,
    chat_history: list[dict] | None,
) -> tuple[str, bool]:
    """Enrichit une question courte ou elliptique avec le contexte de la dernière question utilisateur."""
    cleaned = query.strip()
    if not cleaned or not chat_history:
        return cleaned, False

    words = re.findall(r"[A-Za-zÀ-ÿ\u0600-\u06ff0-9]+", cleaned)
    has_explicit_article = bool(_normalize_article_number(cleaned))
    is_short_or_elliptical = (
        not has_explicit_article
        and (len(words) <= 6 or bool(_FOLLOWUP_START_RE.search(cleaned)))
    )
    if not is_short_or_elliptical:
        return cleaned, False

    previous_user_question = ""
    for msg in reversed(chat_history):
        if msg.get("role") == "user":
            candidate = str(msg.get("content", "")).strip()
            if candidate and candidate.lower() != cleaned.lower():
                previous_user_question = candidate
                break

    if not previous_user_question:
        return cleaned, False

    prev_terms = _extract_query_terms(previous_user_question)
    prev_article = _normalize_article_number(previous_user_question)
    context_bits: list[str] = []
    if prev_article:
        context_bits.append(f"Article {prev_article}")
    if prev_terms:
        context_bits.append(" ".join(prev_terms[:8]))

    if not context_bits:
        return cleaned, False

    enriched = f"{cleaned} ({' - '.join(context_bits)})"
    return enriched, True


def _token_set(text: str) -> set[str]:
    norm = _strip_accents(text.lower())
    return set(re.findall(r"[a-z0-9\u0600-\u06ff]{3,}", norm))


def _jaccard_overlap(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def _load_doc_chunks_sequence(doc_meta: dict) -> tuple[list[dict], dict[str, int]]:
    """Charge (et met en cache) la liste ordonnée des chunks d'un document traité."""
    proc_path = resolve_document_path(doc_meta.get("processed_path"))
    if not proc_path or not proc_path.is_file():
        return [], {}

    key = str(proc_path.resolve())
    mtime = proc_path.stat().st_mtime
    cached = _PROCESSED_CHUNKS_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]

    try:
        payload = json.loads(proc_path.read_text(encoding="utf-8"))
        chunks = payload.get("chunks") or []
        idx_map = {str(ch.get("chunk_id") or ""): i for i, ch in enumerate(chunks)}
        _PROCESSED_CHUNKS_CACHE[key] = (mtime, chunks, idx_map)
        return chunks, idx_map
    except Exception:
        return [], {}


def _extract_heading_article_number(text: str) -> str | None:
    """Retourne le numéro d'article si le texte débute ou contient un titre d'article."""
    m = _ARTICLE_HEADING_START_RE.search(text[:300])
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(1).strip()).lower()


def _trim_at_next_article(text: str, current_art_num: str) -> tuple[str, bool]:
    """Coupe un passage juste avant l'apparition d'un nouvel en-tête d'article différent."""
    for match in _ARTICLE_HEADING_START_RE.finditer(text):
        found_num = re.sub(r"\s+", " ", match.group(1).strip()).lower()
        if found_num != current_art_num:
            prefix = text[: match.start()].strip()
            return prefix, True
    return text, False


def _clean_running_header(text: str) -> str:
    return _RUNNING_HEADER_RE.sub("", text.strip()).strip()


def _expand_article_continuity(
    passage: dict,
    doc_meta: dict,
    max_chars: int = MAX_CONTINUITY_CHARS,
) -> dict:
    """Rattache les passages contigus suivants d'un même article multi-pages.

    Exemple : Article 19 du CGI 2026 (p. 48 -> p. 51).
    - Vérifie la continuité dans `processed/<doc_id>.json`.
    - Ignore les blocs purement constitués de notes de bas de page LF.
    - S'arrête strictement dès qu'un nouvel article (ex. Article 19 bis / Article 20) commence.
    """
    chunk_id = str(passage.get("chunk_id") or "")
    raw_text = str(passage.get("text") or "").strip()
    if not chunk_id or not raw_text:
        return passage

    # N'étend que les passages portant un véritable en-tête d'article (ex. `Article 19.-`)
    current_art_num = _extract_heading_article_number(raw_text)
    if not current_art_num:
        return passage

    chunks, idx_map = _load_doc_chunks_sequence(doc_meta)
    start_idx = idx_map.get(chunk_id)
    if start_idx is None:
        return passage

    start_page = int(passage.get("page_number") or 1)
    end_page = start_page
    merged_parts: list[str] = [_clean_running_header(raw_text)]
    merged_ids: list[str] = [chunk_id]
    total_chars = len(merged_parts[0])

    # Avance séquentiellement sur les passages suivants du même article
    for next_idx in range(start_idx + 1, min(len(chunks), start_idx + 18)):
        nxt = chunks[next_idx]
        nxt_page = int(nxt.get("page_number") or end_page)
        if nxt_page - start_page > MAX_CONTINUITY_PAGES:
            break

        nxt_text = str(nxt.get("text") or "").strip()
        if not nxt_text:
            continue

        # Ignore les blocs purement composés de notes de bas de page LF
        if _is_footnote_only_chunk(nxt_text):
            continue

        cleaned_nxt = _clean_running_header(nxt_text)
        trimmed, hit_new_article = _trim_at_next_article(cleaned_nxt, current_art_num)

        if trimmed:
            if total_chars + len(trimmed) + 2 > max_chars:
                # Garde uniquement jusqu'à la fin de la dernière phrase complète dans le budget
                remaining = max_chars - total_chars - 2
                if remaining > 180:
                    snippet = trimmed[:remaining]
                    last_dot = max(snippet.rfind("."), snippet.rfind(";"), snippet.rfind("\n"))
                    if last_dot > 120:
                        snippet = snippet[: last_dot + 1]
                    merged_parts.append(snippet.strip())
                    end_page = max(end_page, nxt_page)
                    merged_ids.append(str(nxt.get("chunk_id") or ""))
                break

            merged_parts.append(trimmed)
            total_chars += len(trimmed) + 2
            end_page = max(end_page, nxt_page)
            merged_ids.append(str(nxt.get("chunk_id") or ""))

        if hit_new_article:
            break

    enriched = dict(passage)
    enriched["text"] = "\n\n".join(merged_parts)
    enriched["page_end"] = end_page
    enriched["page_label"] = (
        f"{start_page}-{end_page}" if end_page > start_page else str(start_page)
    )
    enriched["merged_chunk_ids"] = merged_ids
    return enriched


def _calibrate_relevance_score(
    hit: dict,
    query_terms: list[str],
    cross_lingual: bool,
    authority_rank: int,
    wants_historical: bool,
    wants_accounting: bool,
) -> float:
    """Calibre le score sur `[0.0, 1.0]` (anisotropie E5 + hiérarchie juridique marocaine)."""
    match_type = str(hit.get("match_type") or "sémantique")
    raw_sim = float(hit.get("raw_similarity", hit.get("score", 0.0)))
    doc_text = str(hit.get("text") or "")
    lexical = _compute_lexical_score(query_terms, doc_text)

    if match_type in ("article_definition+sémantique", "article_definition"):
        sem_norm = max(0.0, min(1.0, (raw_sim - 0.78) / 0.14))
        base = min(1.0, max(0.90, 0.82 + 0.18 * sem_norm))
    elif match_type == "article+sémantique":
        sem_norm = max(0.0, min(1.0, (raw_sim - 0.78) / 0.14))
        base = min(1.0, max(0.82, 0.72 + 0.22 * sem_norm))
    elif match_type == "article":
        base = 0.76 + 0.08 * lexical
    elif cross_lingual:
        sem_norm = max(0.0, min(1.0, (raw_sim - 0.76) / 0.10))
        base = min(1.0, sem_norm + 0.08 * lexical)
    else:
        sem_norm = max(0.0, min(1.0, (raw_sim - 0.78) / 0.14))
        base = 0.65 * sem_norm + 0.35 * lexical

    # Ajustement selon la hiérarchie juridique (sauf demande explicite d'archive / période ancienne)
    if not wants_historical:
        if authority_rank == 1:
            base += 0.07
        elif authority_rank == 2:
            base += 0.04
        elif authority_rank == 4 and not wants_accounting:
            base -= 0.03
        elif authority_rank == 5:
            base -= 0.11

    return round(max(0.0, min(1.0, base)), 4)


def _deduplicate_passages(passages: list[dict], top_k: int) -> list[dict]:
    """Élimine les passages redondants et les fragments déjà fusionnés par continuité d'article."""
    selected: list[dict] = []
    selected_tokens: list[tuple[str, int, set[str]]] = []
    seen_chunk_ids: set[str] = set()

    for item in passages:
        cid = str(item.get("chunk_id") or "")
        merged_ids = set(item.get("merged_chunk_ids") or ([cid] if cid else []))
        if merged_ids & seen_chunk_ids:
            continue

        doc_id = str(item.get("document_id") or "")
        page_num = int(item.get("page_number") or 0)
        tokens = _token_set(str(item.get("text") or ""))

        is_redundant = False
        for prev_doc, prev_page, prev_tokens in selected_tokens:
            overlap = _jaccard_overlap(tokens, prev_tokens)
            if prev_doc == doc_id and abs(prev_page - page_num) <= 1:
                if overlap > DUPLICATE_JACCARD_THRESHOLD:
                    is_redundant = True
                    break
            elif overlap > 0.85:
                is_redundant = True
                break

        if is_redundant:
            continue

        seen_chunk_ids.update(merged_ids)
        selected.append(item)
        selected_tokens.append((doc_id, page_num, tokens))
        if len(selected) >= top_k:
            break

    return selected


def _resolve_eligible_documents(
    catalog_docs: list[dict],
    filters: dict,
) -> tuple[list[str], dict[str, dict]]:
    """Filtre les documents du catalogue selon `legal_status`, `source_nature`, etc."""
    catalog_map: dict[str, dict] = {doc["id"]: doc for doc in catalog_docs}

    req_legal = filters.get("legal_status", DEFAULT_LEGAL_STATUS)
    req_nature = filters.get("source_nature")
    req_cat = filters.get("category")
    req_type = filters.get("document_type")
    req_year = filters.get("year")
    req_doc_id = filters.get("document_id")

    eligible_ids: list[str] = []
    for doc in catalog_docs:
        if not doc.get("vector_indexed"):
            continue
        if req_doc_id and doc["id"] != req_doc_id:
            continue

        doc_legal = doc.get("legal_status", DEFAULT_LEGAL_STATUS)
        if req_legal and req_legal not in ("Tous", "Tous les statuts") and doc_legal != req_legal:
            continue

        doc_nature = doc.get("source_nature", DEFAULT_SOURCE_NATURE)
        if req_nature and req_nature not in ("Toutes", "Toutes les natures") and doc_nature != req_nature:
            continue

        if req_cat and req_cat != "Toutes les catégories" and doc.get("category") != req_cat:
            continue

        if req_type and req_type != "Tous les types" and doc.get("type") != req_type:
            continue

        if req_year is not None and str(req_year).strip() not in ("", "Toutes", "Toutes les années"):
            try:
                if int(doc.get("year", 0)) != int(req_year):
                    continue
            except (TypeError, ValueError):
                pass

        eligible_ids.append(doc["id"])

    return eligible_ids, catalog_map


def retrieve_fiscal_context(
    query: str,
    chat_history: list[dict] | None = None,
    filters: dict | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> dict:
    """Recherche RAG complète (expansion fiscale, multi-requêtes, continuité d'articles, hiérarchie)."""
    active_filters = dict(filters or {})
    active_filters.setdefault("legal_status", DEFAULT_LEGAL_STATUS)

    cleaned_query = (query or "").strip()
    article_filter = active_filters.get("article_filter")

    if not cleaned_query and not article_filter:
        return {
            "has_sufficient_sources": False,
            "passages": [],
            "insufficiency_reason": "La question fiscale est vide.",
            "effective_query": "",
            "used_history_context": False,
            "applied_filters": active_filters,
        }

    vector_status = get_vector_store_status()
    if not vector_status.available:
        return {
            "has_sufficient_sources": False,
            "passages": [],
            "insufficiency_reason": vector_status.detail,
            "effective_query": cleaned_query,
            "used_history_context": False,
            "applied_filters": active_filters,
        }

    if vector_status.total_chunks == 0:
        return {
            "has_sufficient_sources": False,
            "passages": [],
            "insufficiency_reason": (
                "La bibliothèque documentaire ne contient aucun document indexé pour le moment. "
                "Importez d'abord vos PDF fiscaux dans la Bibliothèque documentaire."
            ),
            "effective_query": cleaned_query,
            "used_history_context": False,
            "applied_filters": active_filters,
        }

    catalog_docs = load_documents()
    eligible_doc_ids, catalog_map = _resolve_eligible_documents(catalog_docs, active_filters)
    if not eligible_doc_ids:
        return {
            "has_sufficient_sources": False,
            "passages": [],
            "insufficiency_reason": (
                "Aucun document indexé ne correspond aux filtres sélectionnés "
                f"(statut juridique : {active_filters.get('legal_status')})."
            ),
            "effective_query": cleaned_query,
            "used_history_context": False,
            "applied_filters": active_filters,
        }

    effective_query, used_history = _build_effective_query(cleaned_query, chat_history)
    expanded_query = _expand_acronyms(effective_query)
    cross_lingual = _is_cross_lingual_query(cleaned_query)
    explicit_articles = _extract_all_article_numbers(article_filter or effective_query)

    wants_historical = bool(
        _HISTORICAL_YEAR_RE.search(cleaned_query)
        or re.search(r"\bancien(?:ne)?s?\b|\bavant\s+202|\b2011\b|\bhistorique", cleaned_query, re.IGNORECASE)
    )
    wants_accounting = bool(
        re.search(r"\bcgnc\b|\bcomptab|\bbilan\b|\bcpc\b|\bcompte\s+de\s+produits", cleaned_query, re.IGNORECASE)
    )

    year_val = active_filters.get("year")
    parsed_year: int | None = None
    if year_val is not None and str(year_val).strip() not in ("", "Toutes", "Toutes les années"):
        try:
            parsed_year = int(year_val)
        except (TypeError, ValueError):
            parsed_year = None

    subqueries, is_multi_topic = _plan_fiscal_subqueries(
        original_query=effective_query,
        expanded_query=expanded_query,
        explicit_articles=explicit_articles,
    )

    candidate_k = max(top_k * 3, 15)
    hits_by_subquery: dict[str, list[dict]] = {}
    all_scored: list[dict] = []

    for sub in subqueries:
        sub_query = sub["query"]
        sub_art = article_filter or sub.get("article_hint")
        sub_terms = _extract_query_terms(sub_query)
        # Pour les sous-requêtes d'enrichissement en français issues d'une question AR/EN,
        # la correspondance est monolingue FR -> FR
        sub_cross_lingual = cross_lingual and sub["label"] == "primary"

        raw_hits = search_passages(
            query=sub_query,
            top_k=candidate_k,
            category=active_filters.get("category"),
            document_type=active_filters.get("document_type"),
            year=parsed_year,
            article_filter=sub_art,
            document_id=active_filters.get("document_id"),
            document_ids=eligible_doc_ids,
        )

        sub_scored: list[dict] = []
        for hit in raw_hits:
            doc_id = str(hit.get("document_id") or "")
            doc_meta = catalog_map.get(doc_id, {})
            resolved_pdf = resolve_document_path(doc_meta.get("file_path"))
            file_path_str = (
                str(resolved_pdf)
                if resolved_pdf and resolved_pdf.exists()
                else str(doc_meta.get("file_path") or "")
            )

            doc_name = str(doc_meta.get("name") or hit.get("document_name") or "")
            doc_type = str(doc_meta.get("type") or hit.get("document_type") or "")
            doc_year = int(doc_meta.get("year") or hit.get("year") or 2026)
            legal_ref = str(doc_meta.get("legal_reference") or hit.get("legal_reference") or "")
            short_label = build_short_citation_label(doc_name, doc_year, legal_ref)
            authority_rank, authority_label = compute_legal_authority(doc_meta or hit)

            calibrated_score = _calibrate_relevance_score(
                hit=hit,
                query_terms=sub_terms,
                cross_lingual=sub_cross_lingual,
                authority_rank=authority_rank,
                wants_historical=wants_historical,
                wants_accounting=wants_accounting,
            )

            page_num = int(hit.get("page_number") or 1)
            item = {
                "chunk_id": str(hit.get("chunk_id") or ""),
                "document_id": doc_id,
                "document_name": doc_name,
                "short_label": short_label,
                "legal_reference": legal_ref or short_label,
                "document_type": doc_type,
                "category": str(doc_meta.get("category") or hit.get("category") or ""),
                "source_nature": str(
                    doc_meta.get("source_nature")
                    or hit.get("source_nature")
                    or DEFAULT_SOURCE_NATURE
                ),
                "legal_status": str(
                    doc_meta.get("legal_status")
                    or hit.get("legal_status")
                    or DEFAULT_LEGAL_STATUS
                ),
                "authority_rank": authority_rank,
                "authority_label": authority_label,
                "year": doc_year,
                "page_number": page_num,
                "page_end": page_num,
                "page_label": str(page_num),
                "article_hint": str(hit.get("article_hint") or "Non précisé"),
                "referenced_articles": str(hit.get("referenced_articles") or ""),
                "extraction_method": str(hit.get("extraction_method") or "text"),
                "match_type": str(hit.get("match_type") or "sémantique"),
                "is_article_definition": bool(hit.get("is_article_definition")),
                "score": calibrated_score,
                "raw_similarity": float(hit.get("raw_similarity", hit.get("score", 0.0))),
                "text": str(hit.get("text") or ""),
                "file_path": file_path_str,
                "sub_query_label": sub["label"],
            }
            sub_scored.append(item)

        sub_scored.sort(
            key=lambda x: (
                x["score"],
                1 if x["is_article_definition"] else 0,
                -x["authority_rank"],
                x["raw_similarity"],
            ),
            reverse=True,
        )
        hits_by_subquery[sub["label"]] = sub_scored
        all_scored.extend(sub_scored)

    # Fusion équilibrée en round-robin : garantit le meilleur passage de chaque sous-requête
    # tout en limitant strictement le prompt envoyé au LLM à 4-5 passages pertinents
    target_k = min(max(top_k, 4), 5) if is_multi_topic else min(max(top_k, 1), 5)
    merged_candidates: list[dict] = []
    if len(subqueries) > 1:
        sub_only = [s for s in subqueries if s["label"] != "primary"]
        for rank_idx in range(2):
            for sub in sub_only:
                cands = hits_by_subquery.get(sub["label"], [])
                if rank_idx < len(cands) and cands[rank_idx]["score"] >= float(min_score):
                    merged_candidates.append(cands[rank_idx])

    all_scored.sort(
        key=lambda x: (
            x["score"],
            1 if x["is_article_definition"] else 0,
            -x["authority_rank"],
            x["raw_similarity"],
        ),
        reverse=True,
    )
    merged_candidates.extend(all_scored)

    above_threshold = [p for p in merged_candidates if p["score"] >= float(min_score)]

    # Élagage anti-bruit : écarte les passages très faibles face à une source majeure
    if above_threshold and not is_multi_topic:
        best_score = max(p["score"] for p in above_threshold)
        if best_score >= 0.75:
            min_relative = max(float(min_score), round(best_score - 0.25, 4))
            above_threshold = [p for p in above_threshold if p["score"] >= min_relative]

    # Expansion de continuité multi-pages sur les meilleurs passages (avant déduplication finale)
    expanded_candidates: list[dict] = []
    seen_expand_ids: set[str] = set()
    for p in above_threshold[: max(target_k * 2, 8)]:
        cid = p["chunk_id"]
        if cid in seen_expand_ids:
            continue
        seen_expand_ids.add(cid)
        doc_meta = catalog_map.get(p["document_id"], {})
        expanded_p = _expand_article_continuity(p, doc_meta)
        expanded_candidates.append(expanded_p)

    deduped = _deduplicate_passages(expanded_candidates, top_k=target_k)

    if not deduped:
        best_score = all_scored[0]["score"] if all_scored else 0.0
        return {
            "has_sufficient_sources": False,
            "passages": [],
            "insufficiency_reason": (
                "Aucun passage suffisamment pertinent n'a été trouvé dans les documents "
                f"fiscaux de votre bibliothèque (meilleur score : {best_score:.2f} < seuil {min_score:.2f}). "
                "Cette question semble hors périmètre ou nécessite d'importer des textes complémentaires."
            ),
            "effective_query": expanded_query,
            "used_history_context": used_history,
            "applied_filters": active_filters,
        }

    return {
        "has_sufficient_sources": True,
        "passages": deduped,
        "insufficiency_reason": None,
        "effective_query": expanded_query,
        "used_history_context": used_history,
        "applied_filters": active_filters,
    }
