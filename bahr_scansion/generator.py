"""Synthetic verse generation from meter templates.

For each template position the generator realises a syllable:

1. Poetic licence (zihaf-like): with asymmetric probability the realised
   weight flips relative to the template.  Long positions shorten far
   more often than short positions lengthen, as in real zihaf.
2. With probability ``flexible_rate`` the syllable is drawn from the
   flexible inventory (surface form does not decide the weight).
3. Orthographic noise: with probability ``noise_rate`` a long vowel is
   written short in the surface form (transliteration sloppiness).

Ground truth kept per verse: intended meter, realised weight sequence,
foot boundaries, and per-syllable flags (flexible / licence / noised) for
error analysis.  Everything is generated; no real poetry is involved.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .lexicon import Lexicon, collapse_long_vowel, has_long_vowel
from .meters import METERS, Meter


@dataclass(frozen=True)
class GenParams:
    licence_long_to_short: float = 0.10
    licence_short_to_long: float = 0.03
    flexible_rate: float = 0.14
    noise_rate: float = 0.10


@dataclass
class Verse:
    syllables: list[str]
    weights: str                 # realised ground-truth weights, e.g. "SLLL"
    meter: str
    foot_boundaries: tuple[int, ...]
    flexible: list[bool] = field(default_factory=list)
    licence: list[bool] = field(default_factory=list)
    noised: list[bool] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.syllables)


def generate_verse(rng: random.Random, meter: Meter, lexicon: Lexicon,
                   params: GenParams) -> Verse:
    syllables, weights = [], []
    flexible, licence, noised = [], [], []
    for template_w in meter.pattern:
        realised = template_w
        flip_p = (params.licence_long_to_short if template_w == "L"
                  else params.licence_short_to_long)
        is_licence = rng.random() < flip_p
        if is_licence:
            realised = "S" if template_w == "L" else "L"
        is_flexible = rng.random() < params.flexible_rate
        if is_flexible:
            form = rng.choice(lexicon.flexible)
        elif realised == "L":
            form = rng.choice(lexicon.long)
        else:
            form = rng.choice(lexicon.short)
        is_noised = False
        if has_long_vowel(form) and rng.random() < params.noise_rate:
            collapsed = collapse_long_vowel(form)
            is_noised = collapsed != form
            form = collapsed
        syllables.append(form)
        weights.append(realised)
        flexible.append(is_flexible)
        licence.append(is_licence)
        noised.append(is_noised)
    return Verse(syllables=syllables, weights="".join(weights),
                 meter=meter.name, foot_boundaries=meter.foot_boundaries,
                 flexible=flexible, licence=licence, noised=noised)


def generate_corpus(n: int, lexicon: Lexicon, seed: int,
                    params: GenParams = GenParams(),
                    meters: tuple[Meter, ...] = METERS) -> list[Verse]:
    rng = random.Random(seed)
    return [generate_verse(rng, rng.choice(meters), lexicon, params)
            for _ in range(n)]
