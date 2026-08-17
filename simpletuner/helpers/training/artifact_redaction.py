"""Redaction and temporary staging for externally uploaded run diagnostics."""

from __future__ import annotations

import json
import math
import re
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


REDACTED_SECRET = "[REDACTED_SECRET]"
REDACTED_PATH = "[REDACTED_PATH]"
REDACTED_ENV = "[REDACTED_ENV]"

DEFAULT_MAX_LOG_BYTES = 2 * 1024 * 1024

_SECRET_KEY = re.compile(
    r"(^|_)(token|password|passwd|secret|credential|authorization|api_key|access_key|private_key|cookie|session)($|_)",
    re.IGNORECASE,
)
_PATH_KEY = re.compile(r"(^|_)(path|dir|directory|root|folder|cache)($|_)", re.IGNORECASE)
_HASH_IDENTITY_KEY = re.compile(r"(^|_)(revision|commit|hash|checksum|fingerprint|digest|id)($|_)", re.IGNORECASE)
_TOKEN_VALUE = re.compile(
    r"(?<![A-Za-z0-9])(?:hf_|sk-|ghp_|github_pat_|wandb_)[A-Za-z0-9_.-]{4,}",
    re.IGNORECASE,
)
_AUTHORIZATION = re.compile(
    r"(?im)(\bauthorization\s*[:=]\s*)(?:(?:bearer|basic)\s+)?[^\s,;]+"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?im)(\b(?:hf_token|wandb_api_key|api_key|access_token|auth_token|password|passwd|secret|credential)\b\s*[:=]\s*)[^\s,;]+"
)
_URL_CREDENTIALS = re.compile(r"([a-z][a-z0-9+.-]*://)[^/@\s:]+:[^/@\s]+@", re.IGNORECASE)
_UNIX_PRIVATE_PATH = re.compile(r"(?<![A-Za-z0-9])(?:/home|/Users|/mnt|/tmp|/var/tmp)/[^\s'\"<>]+")
_WINDOWS_ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\+|/)[^\s'\"<>]+")
_HOME_PATH = re.compile(r"(?<![A-Za-z0-9])~(?:/|\\)[^\s'\"<>]+")
_SAFE_ENV_KEYS = {
    "CUDA_VISIBLE_DEVICES",
    "LOCAL_RANK",
    "OMP_NUM_THREADS",
    "RANK",
    "TOKENIZERS_PARALLELISM",
    "WANDB_MODE",
    "WORLD_SIZE",
}
_HUB_REPO_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REDACTED_RECURSION = "[REDACTED_RECURSION]"
_MAX_REDACTION_DEPTH = 32


def _normalized_key(key: Any) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", str(key)).strip("_").lower()


def _is_secret_key(key: Any) -> bool:
    return bool(_SECRET_KEY.search(_normalized_key(key)))


def _is_path_key(key: Any) -> bool:
    return bool(_PATH_KEY.search(_normalized_key(key)))


def _looks_opaque_secret(value: str, *, key: Any = "") -> bool:
    stripped = value.strip()
    if _TOKEN_VALUE.search(stripped):
        return True
    if _HASH_IDENTITY_KEY.search(_normalized_key(key)):
        return False
    if len(stripped) < 32 or any(character.isspace() for character in stripped):
        return False
    categories = (
        any(character.islower() for character in stripped),
        any(character.isupper() for character in stripped),
        any(character.isdigit() for character in stripped),
    )
    return all(categories) and all(character.isalnum() or character in "_-+/.=" for character in stripped)


def _regex_redact_text(text: str) -> str:
    result = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", text)
    result = _AUTHORIZATION.sub(lambda match: f"{match.group(1)}{REDACTED_SECRET}", result)
    result = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}{REDACTED_SECRET}", result)
    result = _TOKEN_VALUE.sub(REDACTED_SECRET, result)
    result = _WINDOWS_ABSOLUTE_PATH.sub(REDACTED_PATH, result)
    result = _UNIX_PRIVATE_PATH.sub(REDACTED_PATH, result)
    result = _HOME_PATH.sub(REDACTED_PATH, result)
    return result


def redact_text(text: Any) -> str:
    """Redact structured JSON or arbitrary config/log text."""

    if not isinstance(text, str):
        text = str(text)
    stripped = text.strip()
    if stripped:
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            pass
        else:
            return json.dumps(redact_artifact_payload(parsed), indent=2, sort_keys=True, ensure_ascii=False)
    return _regex_redact_text(text)


def redact_object_repr(value: Any) -> str:
    try:
        rendered = repr(value)
    except Exception:
        rendered = f"<{type(value).__module__}.{type(value).__qualname__}>"
    return redact_text(rendered)


def redact_artifact_payload(
    value: Any,
    *,
    _environment: bool = False,
    _key: Any = "",
    _seen: set[int] | None = None,
    _depth: int = 0,
) -> Any:
    """Recursively redact values before they cross an external artifact boundary."""

    if _is_secret_key(_key):
        return REDACTED_SECRET
    if _environment and str(_key) not in _SAFE_ENV_KEYS:
        return REDACTED_ENV
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return REDACTED_PATH
    if isinstance(value, str):
        if _is_path_key(_key):
            normalized_key = _normalized_key(_key)
            is_hub_name_or_path = "name_or_path" in normalized_key and bool(_HUB_REPO_ID.fullmatch(value.strip()))
            if not is_hub_name_or_path:
                return REDACTED_PATH
        if _looks_opaque_secret(value, key=_key):
            return REDACTED_SECRET
        return redact_text(value)
    if isinstance(value, bytes):
        return REDACTED_SECRET
    if _depth >= _MAX_REDACTION_DEPTH:
        return _REDACTED_RECURSION
    if _seen is None:
        _seen = set()
    object_id = id(value)
    if object_id in _seen:
        return _REDACTED_RECURSION
    _seen.add(object_id)
    try:
        if isinstance(value, Mapping):
            environment = _environment or _normalized_key(_key) in {"env", "environ", "environment"}
            return {
                str(key): redact_artifact_payload(
                    item,
                    _environment=environment,
                    _key=key,
                    _seen=_seen,
                    _depth=_depth + 1,
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            return [
                redact_artifact_payload(
                    item,
                    _environment=_environment,
                    _key=_key,
                    _seen=_seen,
                    _depth=_depth + 1,
                )
                for item in value
            ]
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            try:
                return redact_artifact_payload(
                    to_dict(),
                    _environment=_environment,
                    _key=_key,
                    _seen=_seen,
                    _depth=_depth + 1,
                )
            except Exception:
                pass
        try:
            attributes = vars(value)
        except (TypeError, AttributeError):
            return redact_object_repr(value)
        return redact_artifact_payload(
            attributes,
            _environment=_environment,
            _key=_key,
            _seen=_seen,
            _depth=_depth + 1,
        )
    finally:
        _seen.discard(object_id)


def _safe_log_name(name: Any) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(name or "log")).strip("_.-") or "log"
    return f"{normalized[:80]}.log"


def _read_log_source(source: Any, max_log_bytes: int) -> tuple[str, bool]:
    if isinstance(source, Path):
        with source.open("rb") as handle:
            payload = handle.read(max_log_bytes + 1)
        truncated = len(payload) > max_log_bytes
        return payload[:max_log_bytes].decode("utf-8", errors="replace"), truncated
    if isinstance(source, bytes):
        truncated = len(source) > max_log_bytes
        return source[:max_log_bytes].decode("utf-8", errors="replace"), truncated
    if isinstance(source, str):
        payload = source.encode("utf-8")
        truncated = len(payload) > max_log_bytes
        return payload[:max_log_bytes].decode("utf-8", errors="replace"), truncated
    if isinstance(source, Sequence):
        payload = "\n".join(str(line) for line in source).encode("utf-8")
        truncated = len(payload) > max_log_bytes
        return payload[:max_log_bytes].decode("utf-8", errors="replace"), truncated
    payload = redact_object_repr(source).encode("utf-8")
    truncated = len(payload) > max_log_bytes
    return payload[:max_log_bytes].decode("utf-8", errors="replace"), truncated


@dataclass(frozen=True, slots=True)
class StagedRedactedArtifacts:
    directory: Path
    files: tuple[Path, ...]


@contextmanager
def stage_redacted_artifacts(
    config: Any,
    logs: Mapping[str, Any] | None = None,
    *,
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    include_config: bool = True,
) -> Iterator[StagedRedactedArtifacts]:
    """Write bounded redacted files into a temporary directory and clean it."""

    if isinstance(max_log_bytes, bool) or not isinstance(max_log_bytes, int) or max_log_bytes <= 0:
        raise ValueError("max_log_bytes must be a positive integer")
    if not include_config and not logs:
        raise ValueError("at least one redacted config or log artifact must be selected")
    with tempfile.TemporaryDirectory(prefix="simpletuner-wandb-redacted-") as directory:
        root = Path(directory)
        staged_files = []
        if include_config:
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(redact_artifact_payload(config), indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
            staged_files.append(config_path)
        for name, source in (logs or {}).items():
            text, truncated = _read_log_source(source, max_log_bytes)
            if truncated:
                text += f"\n[truncated at {max_log_bytes} source bytes]"
            log_path = root / _safe_log_name(name)
            log_path.write_text(redact_text(text), encoding="utf-8")
            staged_files.append(log_path)
        yield StagedRedactedArtifacts(directory=root, files=tuple(staged_files))


__all__ = [
    "DEFAULT_MAX_LOG_BYTES",
    "REDACTED_ENV",
    "REDACTED_PATH",
    "REDACTED_SECRET",
    "StagedRedactedArtifacts",
    "redact_artifact_payload",
    "redact_object_repr",
    "redact_text",
    "stage_redacted_artifacts",
]
