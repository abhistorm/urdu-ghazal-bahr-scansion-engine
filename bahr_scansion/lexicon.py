"""Synthetic Urdu-like syllable lexicon in Roman transliteration.

No real words and no real verses are used.  Syllable *forms* are generated
combinatorially from onsets, vowels and codas:

- short canonical:  CV            (na, mi, su)          -> weight S
- long canonical:   CVV / CVC / CVVC (jaa, dil, raat)   -> weight L
- flexible:         CVh / Ce     (kah, dil-e style)     -> either weight

Flexible forms model the well-known scansion flexibility of syllables
ending in a weak ``h`` and of izafat-like final ``-e``: their surface form
does not by itself decide the weight, so context (the meter) must.

The lexicon is split into disjoint train / held-out form inventories so
that test verses are built from syllable forms never seen in training.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

ONSETS = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "q",
          "r", "s", "t", "v", "z", "kh", "gh", "sh", "ch", "th", "dh", ""]
SHORT_VOWELS = ["a", "i", "u"]
LONG_VOWELS = ["aa", "ee", "oo", "ai", "au"]
CODAS = ["l", "r", "n", "m", "s", "t", "k", "b", "d", "f", "sh", "kh"]


@dataclass(frozen=True)
class Lexicon:
    short: tuple[str, ...]
    long: tuple[str, ...]
    flexible: tuple[str, ...]

    def sizes(self) -> dict[str, int]:
        return {"short": len(self.short), "long": len(self.long),
                "flexible": len(self.flexible)}


def _all_forms() -> tuple[list[str], list[str], list[str]]:
    short, long_, flexible = [], [], []
    for onset in ONSETS:
        for v in SHORT_VOWELS:
            if onset:
                short.append(onset + v)
            flexible.append(onset + v + "h")
            if onset:
                flexible.append(onset + "e")
            for coda in CODAS:
                if onset:
                    long_.append(onset + v + coda)
        for v in LONG_VOWELS:
            if onset:
                long_.append(onset + v)
                for coda in CODAS[:6]:
                    long_.append(onset + v + coda)
    # de-duplicate, keep deterministic order
    dedup = lambda xs: sorted(set(xs))
    return dedup(short), dedup(long_), dedup(flexible)


def build_lexicons(seed: int = 7, heldout_fraction: float = 0.35
                   ) -> tuple[Lexicon, Lexicon]:
    """Return (train_lexicon, heldout_lexicon) with disjoint forms."""
    rng = random.Random(seed)
    pools = []
    for forms in _all_forms():
        forms = list(forms)
        rng.shuffle(forms)
        cut = int(round(len(forms) * (1.0 - heldout_fraction)))
        pools.append((tuple(sorted(forms[:cut])),
                      tuple(sorted(forms[cut:]))))
    train = Lexicon(*[p[0] for p in pools])
    heldout = Lexicon(*[p[1] for p in pools])
    return train, heldout


def collapse_long_vowel(form: str) -> str:
    """Orthographic noise: a long vowel written short (aa -> a, ...)."""
    for lv, sv in (("aa", "a"), ("ee", "i"), ("oo", "u"),
                   ("ai", "a"), ("au", "u")):
        if lv in form:
            return form.replace(lv, sv, 1)
    return form


def has_long_vowel(form: str) -> bool:
    return any(lv in form for lv in LONG_VOWELS)
