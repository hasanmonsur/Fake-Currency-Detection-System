"""Automatic best-profile routing for folder-ingested note images.

Evidence rules (fail-closed, OCR suggestions only — never filenames):

* currency/denomination hints come solely from OCR text read off the image
  itself (Bengali + Latin word signals, digit tokens next to a currency
  word, and the OCR engine's denomination suggestions);
* only *enabled* registered profiles can be selected;
* selection order is exact currency+denomination match, then nearest
  same-currency denomination (or the currency default when no
  denomination was detected), then the configured fallback profile;
* tied or absent signals fall back to the configured profile — the router
  never guesses between currencies;
* routing only picks *which* profile evaluates the note. The full decision
  engine still runs, so a scaffold profile without a trained mandatory
  model escalates to REVIEW/RESCAN instead of PASS.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from ..vision.ocr import BDT_DENOMINATIONS, normalize_digits

INR_DENOMINATIONS = (10, 20, 50, 100, 200, 500, 2000)

# (substring, weight, signal label) matched against normalized OCR text.
_CURRENCY_SIGNALS: dict[str, tuple[tuple[str, int], ...]] = {
    "BDT": (
        ("বাংলাদেশ ব্যাংক", 3),
        ("bangladesh bank", 3),
        ("টাকা", 2),
        ("taka", 2),
        ("বাংলাদেশ", 1),
        ("bangladesh", 1),
    ),
    "INR": (
        ("reserve bank of india", 3),
        ("भारतीय रिज़र्व बैंक", 3),
        ("rupees", 2),
        ("रुपये", 2),
        ("रुपया", 2),
        ("india", 1),
    ),
}

_BENGALI_DENOMINATION_WORDS: dict[str, int] = {
    "দশ": 10,
    "বিশ": 20,
    "পঞ্চাশ": 50,
    "পচাশ": 50,
    "একশত": 100,
    "এক শত": 100,
    "দুইশত": 200,
    "দুই শত": 200,
    # Keys are chandrabindu-free: OCR routinely drops ঁ (e.g. পাচশত for
    # পাঁচশত), and detection strips it from the text before matching.
    "পাচশত": 500,
    "পাচ শত": 500,
    "এক হাজার": 1000,
    "দুই হাজার": 2000,
    "পাচ হাজার": 5000,
}

_ENGLISH_DENOMINATION_WORDS: dict[str, int] = {
    "ten": 10,
    "twenty": 20,
    "fifty": 50,
    "one hundred": 100,
    "two hundred": 200,
    "five hundred": 500,
    "one thousand": 1000,
    "two thousand": 2000,
}

_PLAUSIBLE_DENOMINATIONS: dict[str, tuple[int, ...]] = {
    "BDT": BDT_DENOMINATIONS,
    "INR": INR_DENOMINATIONS,
}


@dataclass(frozen=True)
class CurrencyHints:
    currency: str | None
    denomination: int | None
    confidence: float
    signals: tuple[str, ...]


@dataclass(frozen=True)
class RoutingDecision:
    profile_key: str
    detected_currency: str | None
    detected_denomination: int | None
    basis: str  # "exact" | "currency" | "fallback"
    confidence: float
    signals: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Persisted into the decision context for operator transparency."""
        return {
            "profile_key": self.profile_key,
            "detected_currency": self.detected_currency,
            "detected_denomination": self.detected_denomination,
            "basis": self.basis,
            "confidence": self.confidence,
            "signals": list(self.signals),
        }


def _word_pattern(words: Iterable[str]) -> re.Pattern[str]:
    alternation = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"\b(?:{alternation})\b")


_BENGALI_WORD_RE = _word_pattern(_BENGALI_DENOMINATION_WORDS)
_ENGLISH_WORD_RE = _word_pattern(_ENGLISH_DENOMINATION_WORDS)
# Adjacency evidence must be on the same printed line ([ \t]*, not \s*):
# OCR joins lines with \n, and a junk token on the next line (e.g. "1800"
# under "টাকা") must not vote — it previously tied the real denomination.
_DIGIT_NEAR_CURRENCY_RE = re.compile(r"(\d{1,4})[ \t]*(?:টাকা|taka|rupees|रुपये|रुपया)")
_CURRENCY_DIGIT_RE = re.compile(r"(?:টাকা|taka|rupees|रुपये|रुपया)[ \t]*(\d{1,4})")
# Chandrabindu / joiners OCR drops or inserts inside Bengali conjuncts.
_BN_STRIP = str.maketrans("", "", "\u0981\u200c\u200d")
_PLAUSIBLE_ALL = frozenset(BDT_DENOMINATIONS) | frozenset(INR_DENOMINATIONS)


def detect_currency_hints(ocr_result: dict[str, Any] | None) -> CurrencyHints:
    """Extract currency + denomination hints from an OCR result dict."""
    if not ocr_result:
        return CurrencyHints(None, None, 0.0, ())
    text = normalize_digits(str(ocr_result.get("text") or "")).lower().translate(_BN_STRIP)

    scores: dict[str, int] = {}
    signal_labels: list[str] = []
    for currency, signals in _CURRENCY_SIGNALS.items():
        score = 0
        for needle, weight in signals:
            if needle in text:
                score += weight
                signal_labels.append(f"word:{needle}")
        scores[currency] = score

    # Script evidence: Bangladeshi taka notes are printed in Bengali script,
    # Indian rupee notes in Devanagari — a strong currency signal even when
    # OCR missed the currency word itself.
    if any("\u0980" <= char <= "\u09ff" for char in text):
        scores["BDT"] = scores.get("BDT", 0) + 2
        signal_labels.append("script:bengali")
    if any("\u0900" <= char <= "\u097f" for char in text):
        scores["INR"] = scores.get("INR", 0) + 2
        signal_labels.append("script:devanagari")

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    currency: str | None = None
    confidence = 0.0
    if ranked and ranked[0][1] > 0 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
        currency = ranked[0][0]
        other = ranked[1][1] if len(ranked) > 1 else 0
        confidence = round(ranked[0][1] / (ranked[0][1] + other), 3) if other else 1.0
        signal_labels.append(f"currency:{currency}")

    # Strong evidence: denomination words and same-line currency adjacency.
    # Weak evidence: bare numeral tokens and OCR-engine suggestions. Weak
    # votes may only decide denominations >= 10: a stray single-digit token
    # (e.g. "2" inside garbled OCR) must never outvote real evidence and
    # route a note to BDT:1/2/5 (regression: the 60-taka commemorative note
    # was routed to BDT:2 by a junk "2" suggestion).
    strong: Counter[int] = Counter()
    weak: Counter[int] = Counter()
    for match in _BENGALI_WORD_RE.finditer(text):
        strong[_BENGALI_DENOMINATION_WORDS[match.group(0)]] += 2
    for match in _ENGLISH_WORD_RE.finditer(text):
        strong[_ENGLISH_DENOMINATION_WORDS[match.group(0)]] += 1
    for match in _DIGIT_NEAR_CURRENCY_RE.finditer(text):
        value = int(match.group(1))
        if value in _PLAUSIBLE_ALL:
            strong[value] += 2
    for match in _CURRENCY_DIGIT_RE.finditer(text):
        value = int(match.group(1))
        if value in _PLAUSIBLE_ALL:
            strong[value] += 2
    # Denomination numerals are printed repeatedly (corners + centre), so
    # plausible digit tokens vote by frequency (capped) even without words.
    token_counts = Counter(int(token) for token in re.findall(r"\d+", text))
    for value, count in token_counts.items():
        if value in _PLAUSIBLE_ALL:
            weak[value] += min(count, 3)
    for suggestion in ocr_result.get("denominations") or []:
        if not isinstance(suggestion, dict):
            continue
        value = suggestion.get("suggested")
        if isinstance(value, int) and value in BDT_DENOMINATIONS:
            weak[value] += 2 if suggestion.get("exact") else 1

    pool = strong if strong else {k: v for k, v in weak.items() if k >= 10}
    denomination: int | None = None
    if pool:
        top = max(pool.values())
        winners = [value for value, count in pool.items() if count == top]
        if len(winners) == 1:
            candidate = winners[0]
            plausible = (
                _PLAUSIBLE_DENOMINATIONS.get(currency, ())
                if currency
                else tuple(set(BDT_DENOMINATIONS) | set(INR_DENOMINATIONS))
            )
            if candidate in plausible:
                denomination = candidate
                signal_labels.append(f"denomination:{candidate}")

    return CurrencyHints(currency, denomination, confidence, tuple(signal_labels))


def _version_key(profile: Any) -> tuple[tuple[int, ...], str]:
    try:
        version = tuple(int(part) for part in str(profile.profile_version).split("."))
    except ValueError:
        version = ()
    return (version, str(profile.key))


def route_profile(
    ocr_result: dict[str, Any] | None,
    profiles: Iterable[Any],
    default_key: str,
) -> RoutingDecision:
    """Pick the best enabled profile for an OCR-read note image."""
    hints = detect_currency_hints(ocr_result)
    enabled = [p for p in profiles if getattr(p, "enabled", True)]

    def fallback() -> RoutingDecision:
        return RoutingDecision(
            profile_key=default_key,
            detected_currency=hints.currency,
            detected_denomination=hints.denomination,
            basis="fallback",
            confidence=hints.confidence,
            signals=hints.signals,
        )

    if hints.currency is None:
        return fallback()

    same_currency = [p for p in enabled if str(p.code).upper() == hints.currency]
    if hints.denomination is not None:
        exact = [p for p in same_currency if int(p.denomination) == hints.denomination]
        if exact:
            chosen = max(exact, key=_version_key)
            return RoutingDecision(
                profile_key=str(chosen.key),
                detected_currency=hints.currency,
                detected_denomination=hints.denomination,
                basis="exact",
                confidence=hints.confidence,
                signals=hints.signals,
            )
    if same_currency:
        if hints.denomination is not None:
            # Detected denomination has no exact profile: use the nearest
            # denomination in this currency instead of an arbitrary default.
            chosen = min(
                same_currency,
                key=lambda p: (
                    abs(math.log(hints.denomination / int(p.denomination))),
                    int(p.denomination),
                    str(p.key),
                ),
            )
        else:
            chosen = next((p for p in same_currency if str(p.key) == default_key), None) or min(
                same_currency, key=lambda p: (int(p.denomination), str(p.key))
            )
        return RoutingDecision(
            profile_key=str(chosen.key),
            detected_currency=hints.currency,
            detected_denomination=hints.denomination,
            basis="currency",
            confidence=hints.confidence,
            signals=hints.signals,
        )
    return fallback()
