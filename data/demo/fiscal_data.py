"""Données fictives de démonstration pour Fiscal AI (Fiscalité marocaine).

IMPORTANT :
Les documents et exemples ci-dessous sont fictifs et servent uniquement à
illustrer l'interface avant l'intégration du système RAG.
Le chatbot ne lit pas encore réellement ces documents tant que le RAG n'est
pas connecté.
"""

from __future__ import annotations

DEMO_NOTICE = (
    "Mode démonstration — Le moteur RAG n'est pas encore connecté : "
    "le chatbot simule ses réponses et ne consulte pas encore les PDF de la bibliothèque."
)

DOCUMENT_TYPES: list[str] = [
    "Code Général des Impôts (CGI)",
    "Loi de Finances",
    "Note circulaire DGI",
    "Doctrine & Guide",
    "Jurisprudence fiscale",
    "Autre document PDF",
]

DOCUMENT_CATEGORIES: list[str] = [
    "Impôt sur les Sociétés (IS)",
    "Taxe sur la Valeur Ajoutée (TVA)",
    "Impôt sur le Revenu (IR)",
    "Droits d'enregistrement",
    "Procédures & Contrôle fiscal",
    "Conventions internationales",
    "Fiscalité générale",
]

SOURCE_NATURES: list[str] = [
    "Officiel",
    "Interne",
    "Test",
]

LEGAL_STATUSES: list[str] = [
    "En vigueur",
    "Archive",
]

DEFAULT_DOCUMENTS: list[dict] = [
    {
        "id": "DOC-DEMO-001",
        "name": "CGI_2026_Dispositions_IS_Demo.pdf",
        "type": "Code Général des Impôts (CGI)",
        "category": "Impôt sur les Sociétés (IS)",
        "year": 2026,
        "added_at": "2026-11-18",
        "size_label": "1,8 Mo (démo)",
        "is_demo": True,
        "file_path": None,
        "rag_status": "Prêt pour indexation RAG (démo)",
        "sample_article": "Art. 19 (exemple fictif)",
        "sample_page": "Page 24",
        "sample_excerpt": (
            "[Passage d'exemple fictif] Aperçu de la manière dont un extrait du CGI "
            "relatif à l'Impôt sur les Sociétés sera affiché une fois le RAG connecté."
        ),
    },
    {
        "id": "DOC-DEMO-002",
        "name": "Note_Circulaire_DGI_TVA_Deductions_Demo.pdf",
        "type": "Note circulaire DGI",
        "category": "Taxe sur la Valeur Ajoutée (TVA)",
        "year": 2026,
        "added_at": "2026-11-24",
        "size_label": "940 Ko (démo)",
        "is_demo": True,
        "file_path": None,
        "rag_status": "Prêt pour indexation RAG (démo)",
        "sample_article": "Art. 101 (exemple fictif)",
        "sample_page": "Page 12",
        "sample_excerpt": (
            "[Passage d'exemple fictif] Aperçu d'un extrait de note circulaire DGI "
            "illustrant le format d'affichage d'une source sur la déduction de la TVA."
        ),
    },
    {
        "id": "DOC-DEMO-003",
        "name": "Loi_de_Finances_2026_Mesures_Entreprises_Demo.pdf",
        "type": "Loi de Finances",
        "category": "Fiscalité générale",
        "year": 2026,
        "added_at": "2026-11-10",
        "size_label": "2,4 Mo (démo)",
        "is_demo": True,
        "file_path": None,
        "rag_status": "Prêt pour indexation RAG (démo)",
        "sample_article": "Art. 6 LF (exemple fictif)",
        "sample_page": "Page 8",
        "sample_excerpt": (
            "[Passage d'exemple fictif] Illustration de la restitution d'un passage "
            "de la Loi de Finances avec sa page et sa référence d'article."
        ),
    },
    {
        "id": "DOC-DEMO-004",
        "name": "Procedures_Controle_Fiscal_Maroc_Demo.pdf",
        "type": "Code Général des Impôts (CGI)",
        "category": "Procédures & Contrôle fiscal",
        "year": 2025,
        "added_at": "2026-10-29",
        "size_label": "1,2 Mo (démo)",
        "is_demo": True,
        "file_path": None,
        "rag_status": "Prêt pour indexation RAG (démo)",
        "sample_article": "Art. 212 (exemple fictif)",
        "sample_page": "Page 41",
        "sample_excerpt": (
            "[Passage d'exemple fictif] Format prévu pour citer un article portant "
            "sur la vérification de comptabilité et les garanties du contribuable."
        ),
    },
]

STARTER_PROMPTS: list[str] = [
    "Quels sont les points essentiels à vérifier pour la déduction de la TVA au Maroc ?",
    "Comment s'articule le passage du résultat comptable au résultat fiscal à l'IS ?",
    "Quelles sont les étapes clés lors de la réception d'un avis de vérification fiscale ?",
]
