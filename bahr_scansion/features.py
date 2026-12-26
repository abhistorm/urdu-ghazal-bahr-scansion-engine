"""Orthographic features of a Roman-transliterated syllable.

Features describe the *shape* of the form (vowel length, coda, weak final
``h``, izafat-like ``-e`` ...) rather than its identity, so the model can
generalise to syllable forms held out of training.  Suffix features give a
little sub-lexical detail that still transfers across unseen forms.
"""
from __future__ import annotations

from functools import lru_cache

from .lexicon import has_long_vowel

VOWEL_CHARS = set("aeiou")


@lru_cache(maxsize=None)
def _base_features(form: str) -> dict[str, float]:
    return _compute_features(form, 1, 3)  # neither initial nor final


def syllable_features(form: str, index: int = 0, length: int = 1) -> dict[str, float]:
    if 0 < index < length - 1:
        return _base_features(form)
    return _compute_features(form, index, length)


def _compute_features(form: str, index: int, length: int) -> dict[str, float]:
    feats: dict[str, float] = {"bias": 1.0}
    feats[f"len={min(len(form), 6)}"] = 1.0
    if has_long_vowel(form):
        feats["long_vowel"] = 1.0
    n_vowels = sum(c in VOWEL_CHARS for c in form)
    feats[f"n_vowel_chars={min(n_vowels, 3)}"] = 1.0
    last = form[-1]
    if last == "h":
        feats["ends_weak_h"] = 1.0
    elif last == "e":
        feats["ends_izafat_e"] = 1.0
    elif last not in VOWEL_CHARS:
        feats["has_coda"] = 1.0
    else:
        feats["open_syllable"] = 1.0
    if form[:2] in ("kh", "gh", "sh", "ch", "th", "dh"):
        feats["digraph_onset"] = 1.0
    if form[0] in VOWEL_CHARS:
        feats["vowel_onset"] = 1.0
    feats[f"suffix1={last}"] = 1.0
    # CV-shape of the form (da->CV, dil->CVC, jaa->CVV, kah->CVh).
    # This generalises to unseen forms; identity-like features such as
    # the full suffix would let the model memorise the training lexicon
    # instead of learning syllable shape, which fails on held-out forms.
    shape = "".join("V" if c in VOWEL_CHARS else ("h" if c == "h" else "C")
                    for c in form)
    feats[f"shape={shape}"] = 1.0
    if index == 0:
        feats["verse_initial"] = 1.0
    if index == length - 1:
        feats["verse_final"] = 1.0
    return feats


def heuristic_weight(form: str) -> str:
    """Naive rule baseline: long vowel or any coda (incl. weak h) -> L."""
    if has_long_vowel(form):
        return "L"
    if form[-1] not in VOWEL_CHARS:
        return "L"
    return "S"


def heuristic_weights(syllables: list[str]) -> str:
    return "".join(heuristic_weight(s) for s in syllables)
