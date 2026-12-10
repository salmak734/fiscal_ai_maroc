---
title: Fiscal AI Maroc
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# Fiscal AI Maroc

Assistant spécialisé en fiscalité marocaine (IS, TVA, IR, contrôle fiscal) appuyé sur une base vectorielle **ChromaDB** (`intfloat/multilingual-e5-small`) et l'API **Groq** en streaming.

## Configuration requise dans les *Secrets* du Space Hugging Face

Dans **Settings → Variables and secrets → New secret**, définissez :

- `GROQ_API_KEY` : votre clé API gratuite Groq (https://console.groq.com/keys)
- `FISCAL_AI_ADMIN_PASSWORD` : mot de passe d'accès à l'onglet Administrateur (*Bibliothèque documentaire*)
- *(Optionnel)* `GROQ_MODEL` : modèle Groq par défaut (`qwen/qwen3.8-27b`, avec repli automatique sur `openai/gpt-oss-120b` et `openai/gpt-oss-20b`)

## Profils d'accès

- **Utilisateur (par défaut) :** accès en lecture/conversation au **Consultant fiscal** avec affichage et téléchargement des PDF cités.
- **Administrateur :** accès protégé par mot de passe via le volet *Accès Administrateur* de la barre latérale pour importer, classer, archiver ou synchroniser les PDF fiscaux.
