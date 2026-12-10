"""Service local de génération d'embeddings multilingues (FR / AR / EN).

Architecture légère compatible Cloud (< 450 Mo RAM) et local :
- Priorité 1 : `fastembed` (runtime ONNX léger, sans PyTorch) avec le modèle
  `intfloat/multilingual-e5-small`.
- Priorité 2 (repli optionnel) : `sentence-transformers` s'il est installé
  localement et que `fastembed` est absent.
- Respecte la convention E5 (`passage: ` pour les documents, `query: ` pour les
  questions) avec normalisation L2 stricte afin de rester 100 % compatible avec
  les vecteurs déjà enregistrés dans `data/library/chroma_db/`.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
import sys
from typing import Any

import numpy as np

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Cache mémoire de processus (singleton CLI/tests) + support @st.cache_resource sous Streamlit
_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_ST_CACHED_MODEL_LOADER: Any = None


def _is_streamlit_runtime() -> bool:
    """Retourne True uniquement lorsque le code s'exécute dans une session Streamlit active."""
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def is_fastembed_installed() -> bool:
    """Vérifie sans lever d'exception si `fastembed` (ONNX) est installé."""
    return importlib.util.find_spec("fastembed") is not None


def is_sentence_transformers_installed() -> bool:
    """Vérifie sans lever d'exception si `sentence-transformers` est installé."""
    return importlib.util.find_spec("sentence_transformers") is not None


def is_embedding_backend_available() -> bool:
    """Retourne True si `fastembed` ou `sentence-transformers` est disponible."""
    return is_fastembed_installed() or is_sentence_transformers_installed()


def get_active_embedding_backend() -> str:
    """Retourne `'fastembed'` en priorité, sinon `'sentence-transformers'`, sinon `'none'`."""
    if is_fastembed_installed():
        return "fastembed"
    if is_sentence_transformers_installed():
        return "sentence-transformers"
    return "none"


def _register_fastembed_e5_small(model_name: str) -> None:
    """Enregistre `intfloat/multilingual-e5-small` (ONNX quantifié INT8 ~118 Mo) dans fastembed."""
    if model_name != DEFAULT_EMBEDDING_MODEL:
        return
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    supported = {m["model"] for m in TextEmbedding.list_supported_models()}
    if model_name in supported:
        return

    try:
        TextEmbedding.add_custom_model(
            model=model_name,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf="Xenova/multilingual-e5-small"),
            dim=384,
            model_file="onnx/model_quantized.onnx",
            description="Multilingual E5 Small INT8 ONNX (384-dim, FR/AR/EN, <450 Mo RAM)",
            license="mit",
            size_in_gb=0.12,
        )
    except ValueError:
        # Déjà enregistré dans ce processus
        pass


def _load_embedding_model(backend: str, model_name: str):
    """Charge le modèle d'embeddings sur CPU selon le backend actif (`fastembed` prioritaire)."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    if backend == "fastembed":
        from fastembed import TextEmbedding

        _register_fastembed_e5_small(model_name)
        return TextEmbedding(model_name=model_name, threads=2)

    if backend == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except Exception:
            return SentenceTransformer(model_name, device="cpu")

    raise RuntimeError(
        "Aucun moteur d'embeddings (`fastembed` ou `sentence-transformers`) n'est installé "
        "dans cet environnement Python."
    )


def _get_streamlit_cached_loader():
    """Construit paresseusement le chargeur décoré `@st.cache_resource` sous Streamlit."""
    global _ST_CACHED_MODEL_LOADER
    if _ST_CACHED_MODEL_LOADER is None:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _cached_loader(backend: str, model_name: str):
            return _load_embedding_model(backend, model_name)

        _ST_CACHED_MODEL_LOADER = _cached_loader
    return _ST_CACHED_MODEL_LOADER


def warmup_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> bool:
    """Précharge le modèle d'embeddings en mémoire (via `@st.cache_resource`) dès le démarrage."""
    if not is_embedding_backend_available():
        return False
    model = _get_model(model_name)
    # Exécute une micro-inférence d'amorçage pour initialiser la session ONNX une seule fois
    backend = get_active_embedding_backend()
    if backend == "fastembed":
        next(iter(model.embed(["query: fiscalite"])))
    else:
        model.encode("query: fiscalite", normalize_embeddings=True, show_progress_bar=False)
    return True


def reset_model_cache() -> None:
    """Vide le cache mémoire du modèle d'embeddings (utile pour les tests)."""
    _MODEL_CACHE.clear()
    if _ST_CACHED_MODEL_LOADER is not None and hasattr(_ST_CACHED_MODEL_LOADER, "clear"):
        _ST_CACHED_MODEL_LOADER.clear()


@dataclass
class EmbeddingStatus:
    """État de disponibilité du moteur d'embeddings local."""

    available: bool
    model_name: str
    detail: str
    backend: str = "none"


def get_embedding_status(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbeddingStatus:
    """Retourne l'état de disponibilité du service d'embeddings."""
    backend = get_active_embedding_backend()
    if backend == "fastembed":
        return EmbeddingStatus(
            available=True,
            model_name=model_name,
            backend="fastembed",
            detail=f"Embeddings ONNX prêts via fastembed ({model_name}, FR / AR / EN).",
        )
    if backend == "sentence-transformers":
        return EmbeddingStatus(
            available=True,
            model_name=model_name,
            backend="sentence-transformers",
            detail=f"Embeddings locaux prêts via sentence-transformers ({model_name}, FR / AR / EN).",
        )
    return EmbeddingStatus(
        available=False,
        model_name=model_name,
        backend="none",
        detail=(
            "Aucun moteur d'embeddings (`fastembed` ou `sentence-transformers`) n'est installé "
            "dans cet environnement Python. Lancez l'application avec `.venv312`."
        ),
    )


def _get_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Charge (puis met en cache via `@st.cache_resource` ou singleton) le moteur d'embeddings."""
    backend = get_active_embedding_backend()
    if backend == "none":
        raise RuntimeError(
            "Aucun moteur d'embeddings (`fastembed` ou `sentence-transformers`) n'est installé."
        )

    cache_key = (backend, model_name)
    if _is_streamlit_runtime():
        loader = _get_streamlit_cached_loader()
        model = loader(backend, model_name)
        _MODEL_CACHE[cache_key] = model
        return model

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = _load_embedding_model(backend, model_name)
    _MODEL_CACHE[cache_key] = model
    return model


def _needs_e5_prefix(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _l2_normalize(vec: Any) -> list[float]:
    """Normalise un vecteur en norme L2 unitaire pour la similarité cosinus ChromaDB."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.tolist()


def embed_passages(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> list[list[float]]:
    """Génère les vecteurs d'embeddings normalisés L2 pour une liste de passages."""
    if not texts:
        return []

    backend = get_active_embedding_backend()
    model = _get_model(model_name)
    prepared = (
        [f"passage: {text.strip()}" for text in texts]
        if _needs_e5_prefix(model_name)
        else [text.strip() for text in texts]
    )

    if backend == "fastembed":
        vectors = model.embed(prepared, batch_size=16)
        return [_l2_normalize(vec) for vec in vectors]

    vectors = model.encode(
        prepared,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [_l2_normalize(vec) for vec in vectors]


def embed_query(
    query: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> list[float]:
    """Génère le vecteur d'embedding normalisé L2 pour une question utilisateur."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("La requête de recherche ne peut pas être vide.")

    backend = get_active_embedding_backend()
    model = _get_model(model_name)
    prepared = f"query: {cleaned}" if _needs_e5_prefix(model_name) else cleaned

    if backend == "fastembed":
        vec = next(iter(model.embed([prepared])))
        return _l2_normalize(vec)

    vector = model.encode(
        prepared,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return _l2_normalize(vector)
