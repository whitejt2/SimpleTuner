"""Deterministic semantic-frequency-aware caption dropout primitives."""

from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import math
import os
import time
import unicodedata
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional


SFAD_POLICY_VERSION = 1
SFAD_STATISTICS_SCHEMA_VERSION = 1
MAX_SFAD_VARIANTS = 64


class SFADStatisticsCorruptionError(RuntimeError):
    """Raised when a cached sFAD statistics artifact cannot be trusted."""


def _normalize(value: str, *, case_sensitive: bool) -> str:
    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return normalized if case_sensitive else normalized.casefold()


def _is_word_character(character: str) -> bool:
    if not character:
        return False
    return character == "_" or unicodedata.category(character)[0] in {"L", "M", "N"}


@dataclass(frozen=True, slots=True)
class _CaptionToken:
    text: str
    normalized: str
    start: int
    end: int


def _caption_tokens(caption: str, *, case_sensitive: bool) -> tuple[_CaptionToken, ...]:
    text = str(caption or "")
    tokens = []
    index = 0
    while index < len(text):
        start = index
        if text[index] in {"@", "#"} and index + 1 < len(text) and _is_word_character(text[index + 1]):
            index += 1
        elif not _is_word_character(text[index]):
            index += 1
            continue
        else:
            index += 1
        while index < len(text):
            if _is_word_character(text[index]):
                index += 1
                continue
            if (
                text[index] in {"'", "’", ".", "-"}
                and index + 1 < len(text)
                and _is_word_character(text[index + 1])
            ):
                index += 1
                continue
            break
        token_text = text[start:index]
        normalized = _normalize(token_text, case_sensitive=case_sensitive)
        if normalized:
            tokens.append(_CaptionToken(token_text, normalized, start, index))
    return tuple(tokens)


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CaptionStatistics:
    """Document-frequency and unordered token co-occurrence statistics."""

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self.case_sensitive = bool(case_sensitive)
        self.caption_count = 0
        self.token_counts: Counter[str] = Counter()
        self.pair_counts: Counter[tuple[str, str]] = Counter()

    @staticmethod
    def _pair(first: str, second: str) -> tuple[str, str]:
        return tuple(sorted((first, second)))

    def observe(self, caption: str) -> None:
        self.caption_count += 1
        unique_tokens = sorted({token.normalized for token in _caption_tokens(caption, case_sensitive=self.case_sensitive)})
        self.token_counts.update(unique_tokens)
        self.pair_counts.update(itertools.combinations(unique_tokens, 2))

    def pair_count(self, first: str, second: str) -> int:
        first_key = _normalize(first, case_sensitive=self.case_sensitive)
        second_key = _normalize(second, case_sensitive=self.case_sensitive)
        if not first_key or first_key == second_key:
            return 0
        return int(self.pair_counts.get(self._pair(first_key, second_key), 0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": SFAD_POLICY_VERSION,
            "normalization": "NFKC",
            "case_sensitive": self.case_sensitive,
            "caption_count": self.caption_count,
            "token_counts": [[token, int(count)] for token, count in sorted(self.token_counts.items())],
            "pair_counts": [
                [first, second, int(count)]
                for (first, second), count in sorted(self.pair_counts.items())
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CaptionStatistics":
        if not isinstance(payload, Mapping):
            raise TypeError("sFAD statistics payload must be a mapping")
        if payload.get("version") != SFAD_POLICY_VERSION:
            raise ValueError("unsupported sFAD statistics version")
        if payload.get("normalization") != "NFKC":
            raise ValueError("unsupported sFAD statistics normalization")
        result = cls(case_sensitive=bool(payload.get("case_sensitive", False)))
        caption_count = payload.get("caption_count")
        if isinstance(caption_count, bool) or not isinstance(caption_count, int) or caption_count < 0:
            raise ValueError("sFAD caption_count must be a non-negative integer")
        result.caption_count = caption_count
        try:
            for token, count in payload.get("token_counts", ()):
                if not isinstance(token, str) or isinstance(count, bool) or int(count) < 0:
                    raise ValueError
                result.token_counts[token] = int(count)
            for first, second, count in payload.get("pair_counts", ()):
                if not isinstance(first, str) or not isinstance(second, str) or isinstance(count, bool) or int(count) < 0:
                    raise ValueError
                pair = result._pair(first, second)
                if pair[0] == pair[1]:
                    raise ValueError
                result.pair_counts[pair] = int(count)
        except (TypeError, ValueError) as error:
            raise ValueError("invalid sFAD statistics counters") from error
        return result

    def fingerprint(self) -> str:
        return _canonical_hash(self.to_dict())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CaptionStatistics) and self.to_dict() == other.to_dict()


def caption_records_fingerprint(records: Iterable[tuple[str, str]]) -> str:
    """Fingerprint ordered caption identities and content without retaining raw captions."""
    digest = hashlib.sha256()
    digest.update(f"sfad-caption-records-v{SFAD_STATISTICS_SCHEMA_VERSION}\0".encode("ascii"))
    for sample_id, caption in records:
        for value in (str(sample_id), str(caption or "")):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def sfad_sample_identity(data_backend_id: str, dataset_relative_path: str) -> str:
    return f"{data_backend_id}:{str(dataset_relative_path).replace('\\\\', '/')}"


def _component_cache_identity(component: Any) -> dict[str, Any]:
    if component is None:
        return {"class": None}
    identity = {"class": f"{type(component).__module__}.{type(component).__qualname__}"}
    for source in (component, getattr(component, "config", None)):
        if source is None:
            continue
        for name in ("name_or_path", "_name_or_path", "revision", "_commit_hash"):
            value = getattr(source, name, None)
            if isinstance(value, (str, int, float, bool)) and value not in (None, ""):
                identity[name] = value
    init_kwargs = getattr(component, "init_kwargs", None)
    if isinstance(init_kwargs, Mapping):
        for name in ("name_or_path", "revision", "_commit_hash"):
            value = init_kwargs.get(name)
            if isinstance(value, (str, int, float, bool)) and value not in (None, ""):
                identity[f"init_{name}"] = value
    return identity


def text_embedding_cache_fingerprint(model: Any, text_encoders: Iterable[Any], tokenizers: Iterable[Any]) -> str:
    model_identity = _component_cache_identity(model)
    model_config = getattr(model, "config", None)
    if model_config is not None:
        for name in (
            "model_family",
            "pretrained_model_name_or_path",
            "pretrained_qwen_model_name_or_path",
            "revision",
        ):
            value = getattr(model_config, name, None)
            if isinstance(value, (str, int, float, bool)) and value not in (None, ""):
                model_identity[name] = value
    return _canonical_hash(
        {
            "model": model_identity,
            "text_encoders": [_component_cache_identity(value) for value in text_encoders or ()],
            "tokenizers": [_component_cache_identity(value) for value in tokenizers or ()],
        }
    )


def _parse_protected_phrases(value: Any) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    if isinstance(value, str):
        values = value.replace(";", "\n").replace(",", "\n").splitlines()
    elif isinstance(value, Iterable):
        values = value
    else:
        values = (value,)
    return tuple(str(item).strip() for item in values if str(item).strip())


@dataclass(frozen=True, slots=True)
class SFADRuntimeConfig:
    enabled: bool = False
    protected_phrases: tuple[str, ...] = ()
    case_sensitive: bool = False
    p_min: float = 0.0
    p_max: float = 0.35
    alpha: float = 12.0
    center: float = 0.6
    warmup_steps: int = 0
    full_strength_steps: int = 250
    beta: float = 6.0
    variant_count: int = 4
    seed: int = 0
    max_tokens: int = 4096
    max_pairs: int = 65536
    statistics_scope: str = "dataset"

    @staticmethod
    def _boolean(value: Any) -> bool:
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "1", "yes", "on"}:
                return True
            if normalized in {"false", "0", "no", "off", ""}:
                return False
        return bool(value)

    @staticmethod
    def _source_value(args: Any, backend: Mapping[str, Any], names: tuple[str, ...], default: Any) -> Any:
        for name in names:
            if name in backend and backend[name] is not None:
                return backend[name]
        if isinstance(args, Mapping):
            for name in names:
                if name in args and args[name] is not None:
                    return args[name]
        else:
            values = vars(args) if args is not None and hasattr(args, "__dict__") else {}
            for name in names:
                if name in values and values[name] is not None:
                    return values[name]
        return default

    @classmethod
    def from_sources(cls, args: Any, backend: Optional[Mapping[str, Any]] = None) -> "SFADRuntimeConfig":
        source = dict(backend or {})
        value = lambda names, default: cls._source_value(args, source, names, default)
        statistics_scope = str(value(("sfad_statistics_scope",), "dataset")).strip().casefold()
        if statistics_scope not in {"dataset", "caption"}:
            raise ValueError("sFAD statistics_scope must be 'dataset' or 'caption'")
        return cls(
            enabled=cls._boolean(value(("sfad_caption_dropout_enabled",), False)),
            protected_phrases=_parse_protected_phrases(
                value(("sfad_protected_phrases", "sfad_trigger_tokens"), ())
            ),
            case_sensitive=cls._boolean(value(("sfad_case_sensitive",), False)),
            p_min=float(value(("sfad_p_min",), 0.0)),
            p_max=float(value(("sfad_p_max",), 0.35)),
            alpha=float(value(("sfad_alpha",), 12.0)),
            center=float(value(("sfad_center",), 0.6)),
            warmup_steps=int(value(("sfad_warmup_steps",), 0)),
            full_strength_steps=int(value(("sfad_full_strength_steps",), 250)),
            beta=float(value(("sfad_beta",), 6.0)),
            variant_count=int(value(("sfad_variant_count", "sfad_cache_variant_count"), 4)),
            seed=int(value(("sfad_seed", "sfad_cache_seed"), 0)),
            max_tokens=int(value(("sfad_max_tokens",), 4096)),
            max_pairs=int(value(("sfad_max_pairs",), 65536)),
            statistics_scope=statistics_scope,
        )

    def policy(self) -> "SFADPolicy":
        return SFADPolicy(
            enabled=self.enabled,
            protected_phrases=self.protected_phrases,
            case_sensitive=self.case_sensitive,
            p_min=self.p_min,
            p_max=self.p_max,
            alpha=self.alpha,
            center=self.center,
            warmup_steps=self.warmup_steps,
            full_strength_steps=self.full_strength_steps,
            beta=self.beta,
            seed=self.seed,
        )


@dataclass(frozen=True, slots=True)
class SFADStatisticsSpec:
    """All inputs that determine a reusable sFAD statistics artifact."""

    dataset_fingerprint: str
    protected_phrases: tuple[str, ...] = ()
    case_sensitive: bool = False
    max_tokens: int = 4096
    max_pairs: int = 65536
    policy_version: int = SFAD_POLICY_VERSION
    tokenizer_normalization: str = "NFKC"
    streaming_manifest_fingerprint: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_fingerprint, str) or len(self.dataset_fingerprint) != 64:
            raise ValueError("sFAD dataset_fingerprint must be a SHA-256 hex digest")
        if any(character not in "0123456789abcdef" for character in self.dataset_fingerprint.lower()):
            raise ValueError("sFAD dataset_fingerprint must be a SHA-256 hex digest")
        if isinstance(self.policy_version, bool) or not isinstance(self.policy_version, int) or self.policy_version <= 0:
            raise ValueError("sFAD policy_version must be a positive integer")
        if self.tokenizer_normalization != "NFKC":
            raise ValueError("sFAD tokenizer_normalization must be NFKC")
        for name, value in (("max_tokens", self.max_tokens), ("max_pairs", self.max_pairs)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"sFAD {name} must be a positive integer")
        if self.streaming_manifest_fingerprint is not None:
            value = self.streaming_manifest_fingerprint
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
                raise ValueError("sFAD streaming_manifest_fingerprint must be a SHA-256 hex digest")
        object.__setattr__(self, "dataset_fingerprint", self.dataset_fingerprint.lower())
        object.__setattr__(self, "protected_phrases", tuple(str(value) for value in self.protected_phrases))
        if self.streaming_manifest_fingerprint is not None:
            object.__setattr__(self, "streaming_manifest_fingerprint", self.streaming_manifest_fingerprint.lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_fingerprint": self.dataset_fingerprint,
            "protected_phrases": list(self.protected_phrases),
            "case_sensitive": self.case_sensitive,
            "max_tokens": self.max_tokens,
            "max_pairs": self.max_pairs,
            "policy_version": self.policy_version,
            "tokenizer_normalization": self.tokenizer_normalization,
            "streaming_manifest_fingerprint": self.streaming_manifest_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SFADStatisticsSpec":
        try:
            values = dict(payload)
            values["protected_phrases"] = tuple(values.get("protected_phrases", ()))
            return cls(**values)
        except Exception as error:
            raise SFADStatisticsCorruptionError("invalid sFAD statistics spec") from error

    def fingerprint(self) -> str:
        return _canonical_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class SFADStatisticsArtifact:
    spec: SFADStatisticsSpec
    statistics: CaptionStatistics

    def _payload_without_checksum(self) -> dict[str, Any]:
        return {
            "schema_version": SFAD_STATISTICS_SCHEMA_VERSION,
            "spec_fingerprint": self.spec.fingerprint(),
            "spec": self.spec.to_dict(),
            "statistics": self.statistics.to_dict(),
        }

    def checksum(self) -> str:
        return _canonical_hash(self._payload_without_checksum())

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_without_checksum()
        payload["checksum"] = self.checksum()
        return payload

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], *, expected_spec: Optional[SFADStatisticsSpec] = None
    ) -> "SFADStatisticsArtifact":
        try:
            if payload.get("schema_version") != SFAD_STATISTICS_SCHEMA_VERSION:
                raise SFADStatisticsCorruptionError("unsupported sFAD statistics schema")
            spec = SFADStatisticsSpec.from_dict(payload["spec"])
            if payload.get("spec_fingerprint") != spec.fingerprint():
                raise SFADStatisticsCorruptionError("sFAD statistics spec fingerprint is invalid")
            if expected_spec is not None and spec != expected_spec:
                raise SFADStatisticsCorruptionError("sFAD statistics spec does not match the requested inputs")
            statistics = CaptionStatistics.from_dict(payload["statistics"])
            artifact = cls(spec=spec, statistics=statistics)
            if payload.get("checksum") != artifact.checksum():
                raise SFADStatisticsCorruptionError("sFAD statistics checksum is invalid")
            return artifact
        except SFADStatisticsCorruptionError:
            raise
        except Exception as error:
            raise SFADStatisticsCorruptionError("sFAD statistics artifact is invalid") from error

    @classmethod
    def load(
        cls, path: str | Path, *, expected_spec: Optional[SFADStatisticsSpec] = None
    ) -> "SFADStatisticsArtifact":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise
        except Exception as error:
            raise SFADStatisticsCorruptionError("sFAD statistics cache is not valid JSON") from error
        if not isinstance(payload, Mapping):
            raise SFADStatisticsCorruptionError("sFAD statistics cache root must be an object")
        return cls.from_dict(payload, expected_spec=expected_spec)

    def write_atomic(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            os.chmod(destination, 0o600)
        finally:
            temporary.unlink(missing_ok=True)


class _BoundedCounter:
    """Deterministic Space-Saving counter with a strict key bound."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.counts: dict[Any, int] = {}
        self._heap: list[tuple[int, str, Any]] = []

    @staticmethod
    def _sort_key(key: Any) -> str:
        return json.dumps(key, ensure_ascii=False, separators=(",", ":"))

    def _push(self, key: Any) -> None:
        heapq.heappush(self._heap, (self.counts[key], self._sort_key(key), key))
        if self.limit and len(self._heap) > self.limit * 2:
            self._heap = [(count, self._sort_key(item), item) for item, count in self.counts.items()]
            heapq.heapify(self._heap)

    def _minimum(self) -> tuple[Any, int]:
        while self._heap:
            count, _sort_key, key = heapq.heappop(self._heap)
            if self.counts.get(key) == count:
                return key, count
        raise RuntimeError("bounded counter heap is empty")

    def observe(self, key: Any) -> None:
        if self.limit == 0:
            return
        if key in self.counts:
            self.counts[key] += 1
            self._push(key)
            return
        if len(self.counts) < self.limit:
            self.counts[key] = 1
            self._push(key)
            return
        discarded, minimum = self._minimum()
        del self.counts[discarded]
        self.counts[key] = minimum + 1
        self._push(key)


class SFADStatisticsBuilder:
    """Build bounded statistics from a repeatable finite caption record source."""

    def __init__(
        self,
        caption_factory: Callable[[], Iterable[tuple[str, str]]],
        *,
        clock: Callable[[], float] = time.monotonic,
        heartbeat: Optional[Callable[[dict[str, Any]], None]] = None,
        heartbeat_interval_seconds: float = 30.0,
    ) -> None:
        if heartbeat_interval_seconds <= 0:
            raise ValueError("sFAD heartbeat_interval_seconds must be positive")
        self.caption_factory = caption_factory
        self.clock = clock
        self.heartbeat = heartbeat
        self.heartbeat_interval_seconds = float(heartbeat_interval_seconds)

    def _emit(self, event: dict[str, Any]) -> None:
        if self.heartbeat is None:
            return
        public = {key: event[key] for key in ("event", "pass", "processed", "elapsed") if key in event}
        try:
            self.heartbeat(public)
        except Exception:
            # Progress callbacks must never expose or interrupt private-caption processing.
            return

    def _iter_with_heartbeat(
        self, records: Iterable[tuple[str, str]], *, pass_number: int, started: float
    ) -> Iterator[tuple[str, str]]:
        last = started
        processed = 0
        for sample_id, caption in records:
            processed += 1
            now = self.clock()
            if now - last >= self.heartbeat_interval_seconds:
                self._emit(
                    {"event": "progress", "pass": pass_number, "processed": processed, "elapsed": now - started}
                )
                last = now
            yield str(sample_id), str(caption or "")

    @staticmethod
    def _protected_tokens(spec: SFADStatisticsSpec) -> set[str]:
        matcher = ProtectedPhraseMatcher(spec.protected_phrases, case_sensitive=spec.case_sensitive)
        return {
            token.normalized
            for phrase in matcher.phrases
            for token in _caption_tokens(phrase, case_sensitive=spec.case_sensitive)
        }

    def build(self, spec: SFADStatisticsSpec) -> SFADStatisticsArtifact:
        started = self.clock()
        protected = self._protected_tokens(spec)
        if len(protected) > spec.max_tokens:
            raise ValueError("sFAD max_tokens must accommodate every protected trigger token")
        candidates = _BoundedCounter(spec.max_tokens - len(protected))
        for _sample_id, caption in self._iter_with_heartbeat(
            self.caption_factory(), pass_number=1, started=started
        ):
            unique = {token.normalized for token in _caption_tokens(caption, case_sensitive=spec.case_sensitive)}
            for token in sorted(unique - protected):
                candidates.observe(token)
        selected = protected | set(candidates.counts)

        token_counts: Counter[str] = Counter()
        pair_counter = _BoundedCounter(spec.max_pairs)
        caption_count = 0
        for _sample_id, caption in self._iter_with_heartbeat(
            self.caption_factory(), pass_number=2, started=started
        ):
            caption_count += 1
            unique = sorted(
                {
                    token.normalized
                    for token in _caption_tokens(caption, case_sensitive=spec.case_sensitive)
                    if token.normalized in selected
                }
            )
            token_counts.update(unique)
            for pair in itertools.combinations(unique, 2):
                pair_counter.observe(pair)

        statistics = CaptionStatistics(case_sensitive=spec.case_sensitive)
        statistics.caption_count = caption_count
        statistics.token_counts = token_counts
        statistics.pair_counts = Counter(pair_counter.counts)
        finished = self.clock()
        self._emit({"event": "complete", "pass": 2, "processed": caption_count, "elapsed": finished - started})
        return SFADStatisticsArtifact(spec=spec, statistics=statistics)

    def build_or_load(
        self, destination: str | Path, spec: SFADStatisticsSpec, *, refresh: bool = False
    ) -> SFADStatisticsArtifact:
        path = Path(destination)
        if path.exists() and not refresh:
            try:
                return SFADStatisticsArtifact.load(path, expected_spec=spec)
            except SFADStatisticsCorruptionError:
                pass
        artifact = self.build(spec)
        artifact.write_atomic(path)
        return artifact

    def build_distributed(
        self,
        destination: str | Path,
        spec: SFADStatisticsSpec,
        *,
        accelerator: Any,
        refresh: bool = False,
    ) -> SFADStatisticsArtifact:
        if bool(getattr(accelerator, "is_main_process", False)):
            self.build_or_load(destination, spec, refresh=refresh)
        wait = getattr(accelerator, "wait_for_everyone", None)
        if callable(wait):
            wait()
        return SFADStatisticsArtifact.load(destination, expected_spec=spec)


@dataclass(frozen=True, slots=True)
class ProtectedPhraseMatch:
    phrase: str
    text: str
    start: int
    end: int
    token_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _CompiledPhrase:
    phrase: str
    tokens: tuple[str, ...]
    order: int


class ProtectedPhraseMatcher:
    """Find non-overlapping protected phrases with longest-match precedence."""

    def __init__(self, phrases: Iterable[str], *, case_sensitive: bool = False) -> None:
        self.case_sensitive = bool(case_sensitive)
        compiled = []
        seen = set()
        for order, raw_phrase in enumerate(phrases or ()):
            phrase = str(raw_phrase).strip()
            phrase_tokens = tuple(
                token.normalized for token in _caption_tokens(phrase, case_sensitive=self.case_sensitive)
            )
            if not phrase_tokens or phrase_tokens in seen:
                continue
            seen.add(phrase_tokens)
            compiled.append(_CompiledPhrase(phrase=phrase, tokens=phrase_tokens, order=order))
        self._phrases = tuple(compiled)
        by_first: dict[str, list[_CompiledPhrase]] = {}
        for phrase in self._phrases:
            by_first.setdefault(phrase.tokens[0], []).append(phrase)
        self._by_first = {
            token: tuple(sorted(values, key=lambda value: (-len(value.tokens), value.order)))
            for token, values in by_first.items()
        }

    @property
    def phrases(self) -> tuple[str, ...]:
        return tuple(phrase.phrase for phrase in self._phrases)

    @staticmethod
    def _whitespace_separated(caption: str, tokens: tuple[_CaptionToken, ...], start: int, count: int) -> bool:
        for index in range(start, start + count - 1):
            if not caption[tokens[index].end : tokens[index + 1].start].isspace():
                return False
        return True

    def find_matches(self, caption: str) -> tuple[ProtectedPhraseMatch, ...]:
        caption = str(caption or "")
        tokens = _caption_tokens(caption, case_sensitive=self.case_sensitive)
        matches = []
        index = 0
        while index < len(tokens):
            selected = None
            for candidate in self._by_first.get(tokens[index].normalized, ()):
                end_index = index + len(candidate.tokens)
                if end_index > len(tokens):
                    continue
                actual = tuple(token.normalized for token in tokens[index:end_index])
                if actual != candidate.tokens:
                    continue
                if not self._whitespace_separated(caption, tokens, index, len(candidate.tokens)):
                    continue
                selected = candidate
                break
            if selected is None:
                index += 1
                continue
            end_index = index + len(selected.tokens)
            start_character = tokens[index].start
            end_character = tokens[end_index - 1].end
            matches.append(
                ProtectedPhraseMatch(
                    phrase=selected.phrase,
                    text=caption[start_character:end_character],
                    start=start_character,
                    end=end_character,
                    token_indices=tuple(range(index, end_index)),
                )
            )
            index = end_index
        return tuple(matches)


@dataclass(frozen=True, slots=True)
class SFADResult:
    caption: str
    dropped_tokens: int
    protected_phrases: int
    output_tokens: int
    effective_strength: float
    skipped_reason: Optional[str] = None

    def metrics(self) -> dict[str, float]:
        return {
            "sfad/dropped_tokens": float(self.dropped_tokens),
            "sfad/protected_phrase_hits": float(self.protected_phrases),
            "sfad/output_tokens": float(self.output_tokens),
            "sfad/effective_strength": float(self.effective_strength),
            "sfad/skipped_captions": float(self.skipped_reason is not None),
        }


class SFADPolicy:
    """Pure deterministic sFAD probability schedule and caption transform."""

    def __init__(
        self,
        *,
        protected_phrases: Iterable[str] = (),
        enabled: bool = True,
        case_sensitive: bool = False,
        p_min: float = 0.0,
        p_max: float = 0.35,
        alpha: float = 12.0,
        center: float = 0.6,
        warmup_steps: int = 0,
        full_strength_steps: int = 250,
        beta: float = 6.0,
        seed: int = 0,
    ) -> None:
        self.enabled = bool(enabled)
        self.case_sensitive = bool(case_sensitive)
        self.p_min = self._bounded_probability("p_min", p_min)
        self.p_max = self._bounded_probability("p_max", p_max)
        if self.p_min > self.p_max:
            raise ValueError("sFAD p_min must be less than or equal to p_max")
        self.alpha = self._finite_nonnegative("alpha", alpha)
        self.center = self._bounded_probability("center", center)
        self.beta = self._finite_nonnegative("beta", beta)
        self.warmup_steps = self._nonnegative_integer("warmup_steps", warmup_steps)
        self.full_strength_steps = self._nonnegative_integer("full_strength_steps", full_strength_steps)
        if self.full_strength_steps < self.warmup_steps:
            raise ValueError("sFAD full_strength_steps must be greater than or equal to warmup_steps")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("sFAD seed must be an integer")
        self.seed = seed
        self.matcher = ProtectedPhraseMatcher(protected_phrases, case_sensitive=self.case_sensitive)

    @staticmethod
    def _bounded_probability(name: str, value: Any) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"sFAD {name} must be a number between 0 and 1") from error
        if not math.isfinite(result) or result < 0.0 or result > 1.0:
            raise ValueError(f"sFAD {name} must be a number between 0 and 1")
        return result

    @staticmethod
    def _finite_nonnegative(name: str, value: Any) -> float:
        try:
            result = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"sFAD {name} must be a finite non-negative number") from error
        if not math.isfinite(result) or result < 0.0:
            raise ValueError(f"sFAD {name} must be a finite non-negative number")
        return result

    @staticmethod
    def _nonnegative_integer(name: str, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"sFAD {name} must be a non-negative integer")
        return value

    @property
    def protected_phrases(self) -> tuple[str, ...]:
        return self.matcher.phrases

    def strength(self, step: int) -> float:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("sFAD step must be a non-negative integer")
        if step < self.warmup_steps:
            return 0.0
        if self.full_strength_steps <= self.warmup_steps or step >= self.full_strength_steps:
            return 1.0
        progress = (step - self.warmup_steps) / (self.full_strength_steps - self.warmup_steps)
        return max(0.0, min(1.0, 1.0 - math.exp(-self.beta * progress)))

    def token_drop_probability(
        self,
        token: str,
        protected_tokens: Iterable[str],
        statistics: CaptionStatistics,
        *,
        step: int,
    ) -> float:
        token_key = _normalize(token, case_sensitive=statistics.case_sensitive)
        protected_keys = {
            _normalize(value, case_sensitive=statistics.case_sensitive) for value in protected_tokens
        }
        protected_keys.discard("")
        if not token_key or token_key in protected_keys:
            return 0.0
        total = max(1, int(statistics.token_counts.get(token_key, 0)))
        association = max(
            (statistics.pair_count(token_key, protected) / total for protected in protected_keys),
            default=0.0,
        )
        sigmoid_input = self.alpha * (association - self.center)
        if sigmoid_input >= 0.0:
            shaped = 1.0 / (1.0 + math.exp(-sigmoid_input))
        else:
            exponential = math.exp(sigmoid_input)
            shaped = exponential / (1.0 + exponential)
        base = self.p_min + (self.p_max - self.p_min) * shaped
        return max(0.0, min(1.0, base * self.strength(step)))

    def _uniform(self, *, sample_id: str, step: int, token_index: int, token: str) -> float:
        payload = f"{SFAD_POLICY_VERSION}\0{self.seed}\0{sample_id}\0{step}\0{token_index}\0{token}"
        integer = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")
        return integer / float(2**64)

    def apply(
        self,
        caption: str,
        statistics: CaptionStatistics,
        *,
        sample_id: str,
        step: int,
    ) -> SFADResult:
        caption = str(caption or "")
        tokens = _caption_tokens(caption, case_sensitive=self.case_sensitive)
        strength = self.strength(step)
        if not self.enabled:
            return SFADResult(caption, 0, 0, len(tokens), strength, "disabled")
        if not caption.strip() or not tokens:
            return SFADResult(caption, 0, 0, len(tokens), strength, "empty_caption")
        matches = self.matcher.find_matches(caption)
        if not matches:
            return SFADResult(caption, 0, 0, len(tokens), strength, "no_protected_phrase")
        if strength == 0.0:
            return SFADResult(caption, 0, len(matches), len(tokens), 0.0)

        protected_indices = {index for match in matches for index in match.token_indices}
        matches_by_start = {match.token_indices[0]: match for match in matches}
        protected_tokens = tuple(tokens[index].normalized for index in sorted(protected_indices))
        kept = []
        kept_token_count = 0
        dropped = 0
        sample_identity = str(sample_id)
        index = 0
        while index < len(tokens):
            token = tokens[index]
            protected_match = matches_by_start.get(index)
            if protected_match is not None:
                kept.append(protected_match.text)
                kept_token_count += len(protected_match.token_indices)
                index = protected_match.token_indices[-1] + 1
                continue
            probability = self.token_drop_probability(
                token.normalized,
                protected_tokens,
                statistics,
                step=step,
            )
            if self._uniform(
                sample_id=sample_identity,
                step=step,
                token_index=index,
                token=token.normalized,
            ) < probability:
                dropped += 1
            else:
                kept.append(token.text)
                kept_token_count += 1
            index += 1
        output = " ".join(kept).strip()
        if not output:
            output = matches[0].text.strip()
        return SFADResult(output, dropped, len(matches), kept_token_count, strength)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": SFAD_POLICY_VERSION,
            "enabled": self.enabled,
            "protected_phrases": list(self.protected_phrases),
            "case_sensitive": self.case_sensitive,
            "p_min": self.p_min,
            "p_max": self.p_max,
            "alpha": self.alpha,
            "center": self.center,
            "warmup_steps": self.warmup_steps,
            "full_strength_steps": self.full_strength_steps,
            "beta": self.beta,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SFADPolicy":
        if not isinstance(payload, Mapping):
            raise TypeError("sFAD policy payload must be a mapping")
        if payload.get("version") != SFAD_POLICY_VERSION:
            raise ValueError("unsupported sFAD policy version")
        values = dict(payload)
        values.pop("version", None)
        return cls(**values)

    def fingerprint(self) -> str:
        return _canonical_hash(self.to_dict())


@dataclass(frozen=True, slots=True)
class SFADCaptionVariant:
    """A stable, precomputable caption variant and its diagnostic metadata."""

    variant_id: str
    caption: str
    is_original: bool
    variant_index: int
    metrics: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "caption": self.caption,
            "is_original": self.is_original,
            "variant_index": self.variant_index,
            "metrics": {str(key): float(value) for key, value in sorted(self.metrics.items())},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SFADCaptionVariant":
        if not isinstance(payload, Mapping):
            raise TypeError("sFAD caption variant payload must be a mapping")
        variant_id = payload.get("variant_id")
        caption = payload.get("caption")
        if not isinstance(variant_id, str) or not variant_id:
            raise ValueError("sFAD caption variant requires a stable variant_id")
        if not isinstance(caption, str):
            raise ValueError("sFAD caption variant requires caption text")
        try:
            metrics = {str(key): float(value) for key, value in dict(payload.get("metrics") or {}).items()}
        except (TypeError, ValueError) as error:
            raise ValueError("sFAD caption variant metrics must be numeric") from error
        variant_index = payload.get("variant_index", 0 if payload.get("is_original", False) else 1)
        if isinstance(variant_index, bool) or not isinstance(variant_index, int) or variant_index < 0:
            raise ValueError("sFAD caption variant index must be a non-negative integer")
        return cls(
            variant_id=variant_id,
            caption=caption,
            is_original=bool(payload.get("is_original", False)),
            variant_index=variant_index,
            metrics=metrics,
        )


def _variant_id(
    *,
    caption: str,
    sample_id: str,
    policy_fingerprint: str,
    statistics_fingerprint: str,
    encoder_fingerprint: str,
    ordinal: int,
) -> str:
    return _canonical_hash(
        {
            "version": SFAD_POLICY_VERSION,
            "caption": caption,
            "sample_id": sample_id,
            "policy": policy_fingerprint,
            "statistics": statistics_fingerprint,
            "encoder": encoder_fingerprint,
            "ordinal": ordinal,
        }
    )[:24]


def build_sfad_caption_variants(
    caption: str,
    *,
    sample_id: str,
    policy: SFADPolicy,
    statistics: CaptionStatistics,
    variant_count: int,
    encoder_fingerprint: str = "",
) -> tuple[SFADCaptionVariant, ...]:
    """Materialize at most ``variant_count`` unique full-strength variants, including the original."""
    if (
        isinstance(variant_count, bool)
        or not isinstance(variant_count, int)
        or variant_count <= 0
        or variant_count > MAX_SFAD_VARIANTS
    ):
        raise ValueError(f"sFAD variant_count must be between 1 and {MAX_SFAD_VARIANTS}")
    caption = str(caption or "")
    sample_id = str(sample_id)
    policy_fingerprint = policy.fingerprint()
    statistics_fingerprint = statistics.fingerprint()
    original_tokens = _caption_tokens(caption, case_sensitive=policy.case_sensitive)
    original_matches = policy.matcher.find_matches(caption)
    original_metrics = {
        "sfad/dropped_tokens": 0.0,
        "sfad/protected_phrase_hits": float(len(original_matches)),
        "sfad/output_tokens": float(len(original_tokens)),
        "sfad/effective_strength": 0.0,
        "sfad/skipped_captions": float(not policy.enabled or not original_tokens or not original_matches),
    }
    variants = [
        SFADCaptionVariant(
            variant_id=_variant_id(
                caption=caption,
                sample_id=sample_id,
                policy_fingerprint=policy_fingerprint,
                statistics_fingerprint=statistics_fingerprint,
                encoder_fingerprint=str(encoder_fingerprint),
                ordinal=0,
            ),
            caption=caption,
            is_original=True,
            variant_index=0,
            metrics=original_metrics,
        )
    ]
    seen = {caption}
    full_strength_step = max(policy.full_strength_steps, policy.warmup_steps, 1)
    # More attempts than slots allow stochastic duplicates to collapse without making work unbounded.
    for attempt in range(1, variant_count * 8 + 1):
        if len(variants) >= variant_count:
            break
        result = policy.apply(
            caption,
            statistics,
            sample_id=f"{sample_id}\0sfad-variant-{attempt}",
            step=full_strength_step,
        )
        if not result.caption.strip() or result.caption in seen:
            continue
        seen.add(result.caption)
        variants.append(
            SFADCaptionVariant(
                variant_id=_variant_id(
                    caption=result.caption,
                    sample_id=sample_id,
                    policy_fingerprint=policy_fingerprint,
                    statistics_fingerprint=statistics_fingerprint,
                    encoder_fingerprint=str(encoder_fingerprint),
                    ordinal=attempt,
                ),
                caption=result.caption,
                is_original=False,
                variant_index=len(variants),
                metrics=result.metrics(),
            )
        )
    return tuple(variants)


def select_sfad_caption_variant(
    variants: Iterable[SFADCaptionVariant | Mapping[str, Any]],
    *,
    seed: int,
    sample_id: str,
    epoch: int,
    global_step: int,
    effective_strength: float,
) -> SFADCaptionVariant:
    """Select a cached variant reproducibly across ranks and exact resume."""
    normalized = tuple(
        value if isinstance(value, SFADCaptionVariant) else SFADCaptionVariant.from_dict(value) for value in variants
    )
    if not normalized:
        raise ValueError("sFAD variant selection requires at least one cached variant")
    original = next((value for value in normalized if value.is_original), normalized[0])
    alternatives = tuple(value for value in normalized if value is not original and not value.is_original)
    strength = float(effective_strength)
    if not math.isfinite(strength) or strength < 0.0 or strength > 1.0:
        raise ValueError("sFAD effective_strength must be between 0 and 1")
    if strength <= 0.0 or not alternatives:
        return original
    payload = f"{SFAD_POLICY_VERSION}\0{int(seed)}\0{sample_id}\0{int(epoch)}\0{int(global_step)}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    gate = int.from_bytes(digest[:8], "big") / float(2**64)
    if gate >= strength:
        return original
    index = int.from_bytes(digest[8:16], "big") % len(alternatives)
    return alternatives[index]


def sfad_variant_cache_key(base_key: str, variant_id: str) -> str:
    if not variant_id:
        raise ValueError("sFAD variant cache key requires a variant_id")
    return f"{base_key}::sfad-v{SFAD_POLICY_VERSION}::{variant_id}"


__all__ = [
    "SFAD_POLICY_VERSION",
    "SFADCaptionVariant",
    "MAX_SFAD_VARIANTS",
    "SFADRuntimeConfig",
    "CaptionStatistics",
    "ProtectedPhraseMatch",
    "ProtectedPhraseMatcher",
    "SFADPolicy",
    "SFADResult",
    "build_sfad_caption_variants",
    "caption_records_fingerprint",
    "select_sfad_caption_variant",
    "sfad_sample_identity",
    "sfad_variant_cache_key",
    "text_embedding_cache_fingerprint",
]
