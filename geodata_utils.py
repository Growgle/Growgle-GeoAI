"""Shared helpers for the Flask server and Vertex ingest scripts."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

CORPUS_FILENAME = "gemini_cleaned_text.json"
SERVICE_ACCOUNT_FILENAME = "vertexmanager-key.json"

# Must stay in sync between ingest (index build) and hybrid search (query).
TFIDF_MAX_FEATURES = 5000
TFIDF_STOP_WORDS = "english"

_BQ_TABLE_RE = re.compile(r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+){2}$")


def env_str(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    if value is None:
        return default
    return value.strip().strip('"').strip("'")


def env_bool(name: str, default: str = "0") -> bool:
    return env_str(name, default).lower() in {"1", "true", "yes", "y"}


def env_int(name: str, default: int) -> int:
    raw = env_str(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def resolve_existing_path(basename: str, override: str | None = None) -> str | None:
    """Return the first existing path among sensible locations.

    Order: explicit override -> alongside this package -> CWD -> parent of this package.
    Falls back to the first candidate even if it does not exist (caller can error).
    """
    candidates: list[str] = []
    if override:
        candidates.append(override)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend(
        [
            os.path.join(base_dir, basename),
            os.path.join(os.getcwd(), basename),
            os.path.join(os.path.dirname(base_dir), basename),
        ]
    )
    for path in candidates:
        try:
            if path and os.path.isfile(path):
                return path
        except OSError:
            logger.debug("Skipping unreadable path candidate %s", path, exc_info=True)
    return candidates[0] if candidates else None


def load_json_object(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def load_corpus_map(corpus_path: str | None = None) -> dict[str, str]:
    path = corpus_path or resolve_existing_path(CORPUS_FILENAME)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            "Corpus file gemini_cleaned_text.json not found or unreadable in expected "
            "locations (cwd, app dir, parent). Set an absolute path if needed."
        )
    data = load_json_object(path)
    return {str(key): "" if value is None else str(value) for key, value in data.items()}


def make_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, stop_words=TFIDF_STOP_WORDS)


def validate_bq_table_id(table_id: str) -> str:
    if not _BQ_TABLE_RE.fullmatch(table_id):
        raise RuntimeError(
            f"Invalid BQ_TABLE {table_id!r}. Expected project.dataset.table with "
            "letters, digits, underscores, or hyphens."
        )
    return table_id


def as_int(value: Any, *, field: str, default: int | None = None) -> int:
    if value is None:
        if default is None:
            raise ValueError(f"'{field}' is required")
        return default
    if isinstance(value, bool) or isinstance(value, (list, dict)):
        raise ValueError(f"'{field}' must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field}' must be an integer") from exc


def as_float(value: Any, *, field: str, default: float | None = None) -> float:
    if value is None:
        if default is None:
            raise ValueError(f"'{field}' is required")
        return default
    if isinstance(value, bool) or isinstance(value, (list, dict)):
        raise ValueError(f"'{field}' must be a number")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field}' must be a number") from exc
