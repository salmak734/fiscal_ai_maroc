"""Service de connexion au modèle de langage (Groq API gratuit prioritaire + Ollama local en secours).

Priorité automatique :
1. Si `GROQ_API_KEY` est défini (dans l'environnement, `.env` ou `st.secrets`),
   utilise l'API compatible OpenAI de Groq (`https://api.groq.com/openai/v1/chat/completions`)
   avec streaming SSE (`stream=True`), modèle par défaut `qwen/qwen3.8-27b` et repli
   automatique sur `openai/gpt-oss-120b` puis `openai/gpt-oss-20b` en cas d'indisponibilité
   ou de limite de débit (HTTP 429).
2. Sinon, bascule automatiquement sur le serveur local gratuit **Ollama**
   (`http://127.0.0.1:11434`, modèle `qwen2.5:3b`).

Utilise uniquement `requests` (déjà installé) avec `temperature=0.1` par défaut.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

GROQ_API_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_CHAT_URL = f"{GROQ_API_BASE_URL}/chat/completions"
# `qwen/qwen3.8-27b` est le modèle actif le plus rapide sur Groq (~0,85 s TTFT, FR/AR/EN)
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_FALLBACK_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)

_GROQ_HTTP_SESSION = requests.Session()

DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")

DEFAULT_TEMPERATURE = 0.1
DEFAULT_NUM_CTX = 3072
DEFAULT_MAX_TOKENS = 480
DEFAULT_GROQ_MAX_TOKENS = 1400
DEFAULT_REPEAT_PENALTY = 1.15
DEFAULT_TIMEOUT_SECONDS = 180
DEFAULT_GROQ_TIMEOUT_SECONDS = 90

_ENV_LOADED = False


def _ensure_env_loaded() -> None:
    """Charge `.env` une fois sans écraser les variables déjà définies par l'OS."""
    global _ENV_LOADED
    if not _ENV_LOADED and ENV_PATH.is_file():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
        _ENV_LOADED = True


def _read_setting(key: str, default: str = "") -> str:
    """Lit une variable depuis `os.environ` (ou `.env`), puis `st.secrets` si disponible."""
    _ensure_env_loaded()
    val = os.getenv(key)
    if val is not None and val.strip():
        return val.strip()

    # Lecture sécurisée de `st.secrets` uniquement dans un contexte Streamlit actif
    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            if key in st.secrets:
                secret_val = str(st.secrets[key] or "").strip()
                if secret_val:
                    return secret_val
        except Exception:
            pass

    return default


def get_groq_api_key() -> str:
    """Retourne la clé API Groq si configurée, sinon une chaîne vide."""
    return _read_setting("GROQ_API_KEY", "")


def get_groq_model() -> str:
    """Retourne le modèle Groq configuré (par défaut `qwen/qwen3.8-27b`)."""
    return _read_setting("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def get_active_provider() -> str:
    """Retourne `'groq'` si `GROQ_API_KEY` est configuré, sinon `'ollama'`."""
    return "groq" if get_groq_api_key() else "ollama"


def get_active_model_name() -> str:
    """Retourne le nom du modèle actif selon le fournisseur sélectionné."""
    if get_active_provider() == "groq":
        return get_groq_model()
    return _read_setting("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


@dataclass
class LlmStatus:
    """État de disponibilité du moteur LLM actif (Groq API ou Ollama local)."""

    available: bool
    server_running: bool
    model_ready: bool
    model_name: str
    provider: str = "ollama"
    provider_label: str = "Ollama local"
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    installed_models: list[str] = field(default_factory=list)
    detail: str = ""


# Alias rétrocompatible pour les appels existants
OllamaStatus = LlmStatus


@dataclass
class LlmResponse:
    """Réponse complète (non-streaming) retournée par le LLM actif."""

    success: bool
    content: str
    model_name: str
    provider: str = "ollama"
    error_message: str | None = None


def _model_matches(target: str, installed_names: list[str]) -> bool:
    """Vérifie si le modèle cible (ex. `qwen2.5:3b`) est présent dans Ollama."""
    target_norm = target.strip().lower()
    for name in installed_names:
        name_norm = name.strip().lower()
        if name_norm == target_norm:
            return True
        if ":" not in target_norm and name_norm == f"{target_norm}:latest":
            return True
    return False


def _check_ollama_local_status(
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 3.0,
) -> LlmStatus:
    """Vérifie que le serveur local Ollama tourne et que le modèle est téléchargé."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.exceptions.ConnectionError:
        return LlmStatus(
            available=False,
            server_running=False,
            model_ready=False,
            model_name=model_name,
            provider="ollama",
            provider_label="Ollama local",
            base_url=base_url,
            detail=(
                "Le service local Ollama ne répond pas sur http://127.0.0.1:11434 "
                "(et aucune clé `GROQ_API_KEY` n'est configurée). "
                "Démarrez Ollama (`ollama serve`) ou configurez `GROQ_API_KEY` dans `.env`."
            ),
        )
    except requests.exceptions.Timeout:
        return LlmStatus(
            available=False,
            server_running=False,
            model_ready=False,
            model_name=model_name,
            provider="ollama",
            provider_label="Ollama local",
            base_url=base_url,
            detail="Le serveur local Ollama met trop de temps à répondre.",
        )
    except Exception as exc:
        return LlmStatus(
            available=False,
            server_running=False,
            model_ready=False,
            model_name=model_name,
            provider="ollama",
            provider_label="Ollama local",
            base_url=base_url,
            detail=f"Impossible de vérifier le statut d'Ollama : {exc}",
        )

    models_raw = payload.get("models") or []
    installed = [str(m.get("name", "")) for m in models_raw if m.get("name")]
    ready = _model_matches(model_name, installed)

    if not ready:
        return LlmStatus(
            available=False,
            server_running=True,
            model_ready=False,
            model_name=model_name,
            provider="ollama",
            provider_label="Ollama local",
            base_url=base_url,
            installed_models=installed,
            detail=(
                f"Ollama est actif, mais le modèle `{model_name}` n'est pas encore téléchargé "
                f"(ou est en cours de téléchargement). Exécutez : `ollama pull {model_name}`."
            ),
        )

    return LlmStatus(
        available=True,
        server_running=True,
        model_ready=True,
        model_name=model_name,
        provider="ollama",
        provider_label="Ollama local",
        base_url=base_url,
        installed_models=installed,
        detail=f"Ollama local actif · modèle `{model_name}` prêt.",
    )


def check_llm_status(
    model_name: str | None = None,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 3.0,
) -> LlmStatus:
    """Retourne l'état du moteur actif : Groq API si `GROQ_API_KEY` est défini, sinon Ollama local."""
    if get_groq_api_key():
        groq_model = model_name or get_groq_model()
        return LlmStatus(
            available=True,
            server_running=True,
            model_ready=True,
            model_name=groq_model,
            provider="groq",
            provider_label="Groq Cloud",
            base_url=GROQ_API_BASE_URL,
            installed_models=[groq_model, *GROQ_FALLBACK_MODELS],
            detail=f"Groq API · {groq_model}",
        )

    ollama_model = model_name or _read_setting("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    return _check_ollama_local_status(
        model_name=ollama_model,
        base_url=base_url,
        timeout=timeout,
    )


def check_ollama_status(
    model_name: str | None = None,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = 3.0,
) -> LlmStatus:
    """Façade rétrocompatible signalant l'état du moteur actif (Groq API ou Ollama local)."""
    return check_llm_status(
        model_name=model_name,
        base_url=base_url,
        timeout=timeout,
    )


def _build_ollama_chat_payload(
    messages: list[dict[str, str]],
    model_name: str,
    temperature: float,
    stream: bool,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Construit la requête JSON pour `/api/chat` d'Ollama."""
    return {
        "model": model_name,
        "messages": messages,
        "stream": stream,
        "options": {
            "temperature": float(temperature),
            "top_p": 0.9,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
            "num_ctx": DEFAULT_NUM_CTX,
            "num_predict": int(max_tokens),
        },
    }


def _format_ollama_http_error(resp: requests.Response, model_name: str) -> str:
    """Produit un message d'erreur clair en français à partir d'une erreur HTTP Ollama."""
    body_text = ""
    try:
        err_json = resp.json()
        body_text = str(err_json.get("error") or "")
    except Exception:
        body_text = (resp.text or "").strip()[:200]

    if resp.status_code == 404 or "not found" in body_text.lower():
        return (
            f"Le modèle local `{model_name}` est introuvable dans Ollama. "
            f"Téléchargez-le gratuitement avec : `ollama pull {model_name}`."
        )
    return f"Erreur Ollama (HTTP {resp.status_code}) : {body_text or 'échec de génération.'}"


def _extract_groq_error_message(resp: requests.Response) -> str:
    """Extrait proprement le message d'erreur JSON Groq sans jamais exposer la clé API."""
    try:
        payload = resp.json()
        err = payload.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or "")[:240]
        if err:
            return str(err)[:240]
    except Exception:
        pass
    return (resp.text or "").strip()[:200]


def _should_retry_with_fallback_model(status_code: int, err_text: str) -> bool:
    """Détermine si une erreur Groq justifie un basculement vers un modèle de repli."""
    if status_code in (404, 429, 500, 502, 503, 504):
        return True
    lower = err_text.lower()
    if status_code == 400 and any(
        cue in lower
        for cue in ("model_not_found", "decommissioned", "does not exist", "not supported", "model")
    ):
        return True
    return False


def _build_groq_candidate_models(primary_model: str) -> list[str]:
    """Construit la liste ordonnée des modèles Groq à tenter (principal + replis)."""
    candidates = [primary_model.strip()]
    for fb in GROQ_FALLBACK_MODELS:
        if fb not in candidates:
            candidates.append(fb)
    return candidates


def _strip_think_stream(chunks: Generator[str, None, None]) -> Generator[str, None, None]:
    """Filtre les éventuelles balises internes `<think>...</think>` lors du streaming."""
    in_think = False
    pending = ""

    for piece in chunks:
        if not piece:
            continue
        pending += piece

        while pending:
            if not in_think:
                start_idx = pending.find("<think>")
                if start_idx != -1:
                    if start_idx > 0:
                        yield pending[:start_idx]
                    pending = pending[start_idx + len("<think>") :]
                    in_think = True
                else:
                    # Conserve un éventuel préfixe partiel de `<think>`
                    keep = 0
                    for tail_len in range(min(len(pending), len("<think>") - 1), 0, -1):
                        if "<think>".startswith(pending[-tail_len:]):
                            keep = tail_len
                            break
                    emit = pending[: len(pending) - keep] if keep else pending
                    if emit:
                        yield emit
                    pending = pending[len(pending) - keep :] if keep else ""
                    break
            else:
                end_idx = pending.find("</think>")
                if end_idx != -1:
                    pending = pending[end_idx + len("</think>") :].lstrip("\r\n")
                    in_think = False
                else:
                    # Garde juste de quoi détecter `</think>` sur la frontière suivante
                    if len(pending) > len("</think>"):
                        pending = pending[-len("</think>") :]
                    break

    if pending and not in_think:
        yield pending


_MOJIBAKE_CUES: tuple[str, ...] = (
    "Ã©",
    "Ã¨",
    "Ãª",
    "Ã«",
    "Ã ",
    "Ã¢",
    "Ã´",
    "Ã®",
    "Ã¯",
    "Ã¹",
    "Ã»",
    "Ã§",
    "Ã‰",
    "Ã€",
    "Ãˆ",
    "Ã”",
    "Â°",
    "Â«",
    "Â»",
    "â€™",
    "â€“",
    "â€œ",
    "â€",
)


def _fix_mojibake(text: str) -> str:
    """Répare défensivement un texte UTF-8 décodé par erreur en Latin-1 (mojibake)."""
    if not text or not any(cue in text for cue in _MOJIBAKE_CUES):
        return text
    for src_enc in ("latin-1", "cp1252"):
        try:
            repaired = text.encode(src_enc).decode("utf-8")
            if repaired:
                return repaired
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def _decode_sse_line(raw_line: bytes | str) -> str:
    """Décode explicitement une ligne de flux HTTP en UTF-8."""
    if isinstance(raw_line, bytes):
        return raw_line.decode("utf-8", errors="replace")
    return raw_line


def _groq_chat_stream_single_model(
    messages: list[dict[str, str]],
    api_key: str,
    model_name: str,
    temperature: float,
    timeout: float,
    max_tokens: int,
) -> Generator[str, None, None]:
    """Streame les jetons SSE d'un modèle Groq unique (`data: {...}`) en UTF-8 strict."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "text/event-stream; charset=utf-8",
    }
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
    }
    if model_name.startswith("openai/gpt-oss-"):
        payload["reasoning_effort"] = "low"

    with _GROQ_HTTP_SESSION.post(
        GROQ_CHAT_URL,
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, timeout),
    ) as resp:
        resp.encoding = "utf-8"
        if resp.status_code >= 400:
            err_msg = _extract_groq_error_message(resp)
            exc = RuntimeError(f"Erreur Groq API (HTTP {resp.status_code}) : {err_msg or 'échec.'}")
            exc.status_code = resp.status_code  # type: ignore[attr-defined]
            exc.err_text = err_msg  # type: ignore[attr-defined]
            raise exc

        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = _decode_sse_line(raw_line).strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue

            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if chunk.get("error"):
                raise RuntimeError(f"Erreur Groq API : {chunk['error']}")

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield _fix_mojibake(str(delta))


def _groq_chat_stream(
    messages: list[dict[str, str]],
    api_key: str,
    model_name: str,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: float = DEFAULT_GROQ_TIMEOUT_SECONDS,
    max_tokens: int = DEFAULT_GROQ_MAX_TOKENS,
) -> Generator[str, None, None]:
    """Streame via Groq API avec repli automatique en cas de 429 ou modèle indisponible."""
    candidates = _build_groq_candidate_models(model_name)
    last_error: Exception | None = None

    for idx, candidate in enumerate(candidates):
        yielded_any = False
        try:
            raw_gen = _groq_chat_stream_single_model(
                messages=messages,
                api_key=api_key,
                model_name=candidate,
                temperature=temperature,
                timeout=timeout,
                max_tokens=max_tokens,
            )
            for token in _strip_think_stream(raw_gen):
                yielded_any = True
                yield token
            return
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                "Impossible de joindre l'API Groq (https://api.groq.com). "
                "Vérifiez votre connexion Internet."
            ) from exc
        except requests.exceptions.Timeout as exc:
            last_error = RuntimeError("Délai dépassé lors de l'appel à l'API Groq.")
            if yielded_any or idx == len(candidates) - 1:
                raise last_error from exc
        except RuntimeError as exc:
            status_code = int(getattr(exc, "status_code", 0) or 0)
            err_text = str(getattr(exc, "err_text", "") or str(exc))
            if status_code == 401:
                raise RuntimeError(
                    "Clé API Groq invalide ou expirée (`GROQ_API_KEY`). "
                    "Vérifiez votre configuration dans `.env` ou les secrets Streamlit."
                ) from exc
            last_error = exc
            if not yielded_any and idx < len(candidates) - 1 and _should_retry_with_fallback_model(
                status_code, err_text
            ):
                continue
            if status_code == 429:
                raise RuntimeError(
                    "Limite de débit gratuite de l'API Groq momentanément atteinte. "
                    "Veuillez patienter quelques secondes puis relancer votre question."
                ) from exc
            raise

    if last_error is not None:
        raise last_error


def _ollama_chat_stream(
    messages: list[dict[str, str]],
    model_name: str = DEFAULT_OLLAMA_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Generator[str, None, None]:
    """Générateur en streaming retournant les morceaux de texte générés par Ollama local."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = _build_ollama_chat_payload(
        messages=messages,
        model_name=model_name,
        temperature=temperature,
        stream=True,
        max_tokens=max_tokens,
    )

    try:
        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=(5, timeout),
        ) as resp:
            resp.encoding = "utf-8"
            if resp.status_code >= 400:
                raise RuntimeError(_format_ollama_http_error(resp, model_name))

            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                decoded_line = _decode_sse_line(raw_line)
                try:
                    chunk = json.loads(decoded_line)
                except json.JSONDecodeError:
                    continue

                if chunk.get("error"):
                    raise RuntimeError(f"Erreur Ollama : {chunk['error']}")

                msg = chunk.get("message") or {}
                delta = msg.get("content")
                if delta:
                    yield _fix_mojibake(str(delta))

                if chunk.get("done"):
                    break
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Impossible de contacter Ollama sur http://127.0.0.1:11434. "
            "Vérifiez que le service local Ollama est bien démarré."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Le délai de génération d'Ollama a été dépassé sur le CPU. "
            "Réessayez avec une question plus ciblée."
        ) from exc


def chat_stream(
    messages: list[dict[str, str]],
    model_name: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> Generator[str, None, None]:
    """Streame les jetons via Groq API (si `GROQ_API_KEY` est défini) ou Ollama local."""
    api_key = get_groq_api_key()
    if api_key:
        resolved_model = model_name or get_groq_model()
        yield from _groq_chat_stream(
            messages=messages,
            api_key=api_key,
            model_name=resolved_model,
            temperature=temperature,
            timeout=timeout if timeout is not None else DEFAULT_GROQ_TIMEOUT_SECONDS,
            max_tokens=max_tokens if max_tokens is not None else DEFAULT_GROQ_MAX_TOKENS,
        )
        return

    resolved_model = model_name or _read_setting("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    yield from _ollama_chat_stream(
        messages=messages,
        model_name=resolved_model,
        temperature=temperature,
        base_url=base_url,
        timeout=timeout if timeout is not None else DEFAULT_TIMEOUT_SECONDS,
        max_tokens=max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS,
    )


def chat_complete(
    messages: list[dict[str, str]],
    model_name: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> LlmResponse:
    """Exécute un appel complet (appuyé sur le streaming) via Groq API ou Ollama local."""
    provider = get_active_provider()
    resolved_model = model_name or get_active_model_name()
    try:
        chunks = list(
            chat_stream(
                messages=messages,
                model_name=resolved_model,
                temperature=temperature,
                base_url=base_url,
                timeout=timeout,
                max_tokens=max_tokens,
            )
        )
        content = _fix_mojibake("".join(chunks).strip())
        if not content:
            return LlmResponse(
                success=False,
                content="",
                model_name=resolved_model,
                provider=provider,
                error_message="Le modèle n'a renvoyé aucun texte.",
            )
        return LlmResponse(
            success=True,
            content=content,
            model_name=resolved_model,
            provider=provider,
            error_message=None,
        )
    except Exception as exc:
        return LlmResponse(
            success=False,
            content="",
            model_name=resolved_model,
            provider=provider,
            error_message=str(exc),
        )
