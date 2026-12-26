"""Classical arud (prosody) meter templates, simplified for a synthetic study.

Weights: ``L`` = long syllable (sab ab-e-khafif / watad elements collapsed to
a binary weight), ``S`` = short syllable.  Each meter is a sequence of feet
(arkan); each foot is a named weight pattern.  These are the textbook foot
patterns for the named bahrs, assembled into hemistich-length templates.
They are a deliberate simplification of full arud (which has more feet,
zihaf variants and anceps rules) and are used here only to generate and
decode synthetic verses.
"""
from __future__ import annotations

from dataclasses import dataclass

# Foot (rukn) name -> weight pattern.  L = long, S = short.
FEET: dict[str, str] = {
    "fa'ulun": "SLL",
    "fa'ilun": "LSL",
    "mafa'ilun": "SLLL",
    "fa'ilatun": "LSLL",
    "mustaf'ilun": "LLSL",
    "mutafa'ilun": "SSLSL",
    "mufa'alatun": "SLSSL",
    "mafa'ilu": "SLLS",
}


@dataclass(frozen=True)
class Meter:
    name: str
    feet: tuple[str, ...]
    gloss: str

    @property
    def pattern(self) -> str:
        return "".join(FEET[f] for f in self.feet)

    @property
    def length(self) -> int:
        return len(self.pattern)

    @property
    def foot_boundaries(self) -> tuple[int, ...]:
        """Syllable indices after which a foot ends (excluding verse end)."""
        bounds, pos = [], 0
        for foot in self.feet[:-1]:
            pos += len(FEET[foot])
            bounds.append(pos)
        return tuple(bounds)


METERS: tuple[Meter, ...] = (
    Meter("hazaj", ("mafa'ilun",) * 3, "mafa'ilun x3"),
    Meter("ramal", ("fa'ilatun",) * 3, "fa'ilatun x3"),
    Meter("rajaz", ("mustaf'ilun",) * 3, "mustaf'ilun x3"),
    Meter("mutaqarib", ("fa'ulun",) * 4, "fa'ulun x4"),
    Meter("khafif", ("fa'ilatun", "mustaf'ilun", "fa'ilatun"),
          "fa'ilatun mustaf'ilun fa'ilatun"),
    Meter("kamil", ("mutafa'ilun",) * 3, "mutafa'ilun x3"),
    Meter("tawil", ("fa'ulun", "mafa'ilun") * 2, "fa'ulun mafa'ilun x2"),
    Meter("basit", ("mustaf'ilun", "fa'ilun") * 2, "mustaf'ilun fa'ilun x2"),
    Meter("madid", ("fa'ilatun", "fa'ilun") * 2, "fa'ilatun fa'ilun x2"),
    Meter("wafir", ("mufa'alatun", "mufa'alatun", "fa'ulun"),
          "mufa'alatun x2 fa'ulun"),
    Meter("sari", ("mustaf'ilun", "mustaf'ilun", "fa'ilun"),
          "mustaf'ilun x2 fa'ilun"),
    Meter("muzari", ("mafa'ilu", "fa'ilatun", "mafa'ilu", "fa'ilatun"),
          "mafa'ilu fa'ilatun x2"),
)

METER_BY_NAME: dict[str, Meter] = {m.name: m for m in METERS}
METER_NAMES: list[str] = [m.name for m in METERS]


def pattern_distance(a: str, b: str) -> int:
    """Hamming distance for equal-length patterns, else Levenshtein."""
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b))
    # classic Levenshtein DP
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
