"""Deterministic semantic-frequency-aware caption dropout primitives."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional


SFAD_POLICY_VERSION = 1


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


__all__ = [
    "SFAD_POLICY_VERSION",
    "CaptionStatistics",
    "ProtectedPhraseMatch",
    "ProtectedPhraseMatcher",
    "SFADPolicy",
    "SFADResult",
]
