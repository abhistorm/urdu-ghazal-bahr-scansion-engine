"""Meter classification by Viterbi alignment against every bahr template.

For a candidate meter, a dynamic-programming alignment (the same family
of recurrence as Viterbi decoding / edit distance) aligns the observed
syllables to template positions with three operations:

- match:     syllable i realised at template position j.  Score is the
             temperature-scaled log-softmax of the perceptron's local
             scores for the template weight (a bounded
             log-probability-like term; raw perceptron margins are
             uncalibrated and would swamp the other penalties, so the
             temperature is tuned on dev as a calibration parameter),
             minus
             an asymmetric licence penalty when the syllable's own best
             weight disagrees with the template (long positions shorten
             under zihaf far more often than short ones lengthen, so
             L-template/S-surface is penalised less than the reverse).
- deletion:  a template position with no syllable (heavy penalty).
- insertion: an extra syllable with no template position (heavy penalty).

The meter with the best total alignment score wins (every candidate must
account for all syllables and all template positions, so totals are
comparable); the backtrace also yields the foot segmentation (taqti).
Baselines: majority meter, and nearest-template on heuristic weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .features import heuristic_weights
from .meters import METERS, Meter, pattern_distance
from .perceptron import StructuredPerceptron


@dataclass
class Scansion:
    meter: str
    pattern: str
    weights: str                  # predicted realised weights
    foot_boundaries: tuple[int, ...]
    score: float
    alignment: list[tuple[int | None, int | None]]  # (syll idx, tmpl idx)


class MeterDecoder:
    def __init__(self, model: StructuredPerceptron,
                 licence_penalty_ls: float = 0.6,
                 licence_penalty_sl: float = 1.8,
                 indel_penalty: float = 6.0,
                 temperature: float = 16.0):
        self.model = model
        self.penalty_ls = licence_penalty_ls   # template L, surface S
        self.penalty_sl = licence_penalty_sl   # template S, surface L
        self.indel = indel_penalty
        self.temperature = temperature

    def _match_score(self, local: dict[str, float], template_w: str) -> float:
        scaled = {k: v / self.temperature for k, v in local.items()}
        peak = max(scaled.values())
        log_norm = peak + math.log(sum(math.exp(v - peak)
                                       for v in scaled.values()))
        score = scaled[template_w] - log_norm
        best = max(local, key=local.get)
        if best != template_w:
            score -= (self.penalty_ls if template_w == "L"
                      else self.penalty_sl)
        return score

    def align(self, syllables: list[str], meter: Meter,
              locals_: list[dict[str, float]] | None = None
              ) -> tuple[float, list[tuple[int | None, int | None]]]:
        n, m = len(syllables), meter.length
        if locals_ is None:
            locals_ = [self.model.local_scores(f, i, n)
                       for i, f in enumerate(syllables)]
        match = [{w: self._match_score(local, w) for w in ("S", "L")}
                 for local in locals_]
        neg = float("-inf")
        dp = [[neg] * (m + 1) for _ in range(n + 1)]
        back: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
        dp[0][0] = 0.0
        for i in range(n + 1):
            for j in range(m + 1):
                if dp[i][j] == neg:
                    continue
                if i < n and j < m:  # match
                    val = dp[i][j] + match[i][meter.pattern[j]]
                    if val > dp[i + 1][j + 1]:
                        dp[i + 1][j + 1], back[i + 1][j + 1] = val, "M"
                if j < m:            # deletion of template position
                    val = dp[i][j] - self.indel
                    if val > dp[i][j + 1]:
                        dp[i][j + 1], back[i][j + 1] = val, "D"
                if i < n:            # insertion of extra syllable
                    val = dp[i][j] - self.indel
                    if val > dp[i + 1][j]:
                        dp[i + 1][j], back[i + 1][j] = val, "I"
        alignment: list[tuple[int | None, int | None]] = []
        i, j = n, m
        while (i, j) != (0, 0):
            op = back[i][j]
            if op == "M":
                alignment.append((i - 1, j - 1)); i, j = i - 1, j - 1
            elif op == "D":
                alignment.append((None, j - 1)); j -= 1
            elif op == "I":
                alignment.append((i - 1, None)); i -= 1
            else:  # unreachable for valid inputs
                break
        alignment.reverse()
        return dp[n][m], alignment

    def scan(self, syllables: list[str]) -> Scansion:
        n = len(syllables)
        locals_ = [self.model.local_scores(f, i, n)
                   for i, f in enumerate(syllables)]
        weights = self.model.predict_weights(syllables)
        best: Scansion | None = None
        for meter in METERS:
            score, alignment = self.align(syllables, meter, locals_)
            if best is None or score > best.score:
                # map template foot boundaries to syllable indices
                tmpl_to_syll = {j: i for i, j in alignment
                                if i is not None and j is not None}
                bounds = tuple(tmpl_to_syll[b] for b in meter.foot_boundaries
                               if b in tmpl_to_syll)
                best = Scansion(
                    meter=meter.name, pattern=meter.pattern,
                    weights=weights,
                    foot_boundaries=bounds, score=score,
                    alignment=alignment)
        assert best is not None
        return best


def nearest_template_meter(syllables: list[str]) -> str:
    """Baseline: heuristic weights + nearest template by pattern distance."""
    observed = heuristic_weights(syllables)
    return min(METERS,
               key=lambda mt: (pattern_distance(observed, mt.pattern),
                               mt.name)).name


def majority_meter(train_meters: list[str]) -> str:
    counts: dict[str, int] = {}
    for name in train_meters:
        counts[name] = counts.get(name, 0) + 1
    return max(sorted(counts), key=lambda k: counts[k])
