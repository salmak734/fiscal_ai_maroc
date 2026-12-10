"""Espaces de l'application Fiscal AI.

L'application est volontairement centrée sur deux espaces essentiels :
- `consultant.py` : chatbot fiscal (page principale par défaut)
- `bibliotheque.py` : gestion des documents PDF pour le futur système RAG
"""

from pages.bibliotheque import render as render_bibliotheque
from pages.consultant import render as render_consultant

__all__ = [
    "render_bibliotheque",
    "render_consultant",
]
