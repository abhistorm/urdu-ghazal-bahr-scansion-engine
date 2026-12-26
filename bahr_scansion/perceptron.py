"""Averaged structured perceptron for syllable-weight sequence labelling.

Implemented from scratch (dict-sparse weights, manual Viterbi).  The model
scores a weight sequence ``y`` for syllables ``x`` as

    sum_i  w . phi(x_i, y_i)  +  sum_i  w . psi(y_{i-1}, y_i)

with local orthographic features phi and transition features psi.
Training is the classic structured perceptron update (gold minus predicted
feature counts) with weight averaging over all update steps, which is
what makes it behave well on the ambiguous flexible syllables.
"""
from __future__ import annotations

import random
from collections import defaultdict

from .features import syllable_features
from .generator import Verse

LABELS = ("S", "L")
START = "<s>"


class StructuredPerceptron:
    def __init__(self) -> None:
        self.weights: dict[str, float] = defaultdict(float)
        self._totals: dict[str, float] = defaultdict(float)
        self._timestamps: dict[str, int] = defaultdict(int)
        self._step = 0
        self.averaged: dict[str, float] | None = None

    # -- scoring ---------------------------------------------------------
    def _w(self, key: str) -> float:
        if self.averaged is not None:
            return self.averaged.get(key, 0.0)
        return self.weights.get(key, 0.0)

    def local_scores(self, form: str, index: int = 0,
                     length: int = 1) -> dict[str, float]:
        feats = syllable_features(form, index, length)
        return {lab: sum(self._w(f"{lab}:{f}") * v for f, v in feats.items())
                for lab in LABELS}

    def transition_score(self, prev: str, cur: str) -> float:
        return self._w(f"trans:{prev}->{cur}")

    def sequence_score(self, syllables: list[str], labels: str) -> float:
        total, prev = 0.0, START
        for i, (form, lab) in enumerate(zip(syllables, labels)):
            total += self.local_scores(form, i, len(syllables))[lab]
            total += self.transition_score(prev, lab)
            prev = lab
        return total

    # -- Viterbi decoding -------------------------------------------------
    def viterbi(self, syllables: list[str]) -> tuple[str, float]:
        if not syllables:
            return "", 0.0
        locals_ = [self.local_scores(f, i, len(syllables))
                   for i, f in enumerate(syllables)]
        dp = {lab: locals_[0][lab] + self.transition_score(START, lab)
              for lab in LABELS}
        back: list[dict[str, str]] = []
        for i in range(1, len(syllables)):
            new_dp, bp = {}, {}
            for lab in LABELS:
                best_prev = max(LABELS, key=lambda p: dp[p] +
                                self.transition_score(p, lab))
                bp[lab] = best_prev
                new_dp[lab] = (dp[best_prev] +
                               self.transition_score(best_prev, lab) +
                               locals_[i][lab])
            dp = new_dp
            back.append(bp)
        last = max(LABELS, key=lambda lab: dp[lab])
        labels = [last]
        for bp in reversed(back):
            labels.append(bp[labels[-1]])
        return "".join(reversed(labels)), dp[last]

    def predict_weights(self, syllables: list[str]) -> str:
        return self.viterbi(syllables)[0]

    # -- training ----------------------------------------------------------
    def _update(self, key: str, delta: float) -> None:
        self._totals[key] += (self._step - self._timestamps[key]) * \
            self.weights[key]
        self._timestamps[key] = self._step
        self.weights[key] += delta

    def _feature_counts(self, syllables: list[str],
                        labels: str) -> dict[str, float]:
        counts: dict[str, float] = defaultdict(float)
        prev = START
        for i, (form, lab) in enumerate(zip(syllables, labels)):
            for f, v in syllable_features(form, i, len(syllables)).items():
                counts[f"{lab}:{f}"] += v
            counts[f"trans:{prev}->{lab}"] += 1.0
            prev = lab
        return counts

    def train(self, verses: list[Verse], epochs: int = 10,
              seed: int = 13) -> list[float]:
        """Train; returns per-epoch training weight accuracy."""
        rng = random.Random(seed)
        history = []
        order = list(range(len(verses)))
        for _ in range(epochs):
            rng.shuffle(order)
            correct = total = 0
            for idx in order:
                verse = verses[idx]
                self._step += 1
                pred, _ = self.viterbi(verse.syllables)
                correct += sum(p == g for p, g in zip(pred, verse.weights))
                total += len(verse.weights)
                if pred != verse.weights:
                    gold = self._feature_counts(verse.syllables,
                                                verse.weights)
                    guessed = self._feature_counts(verse.syllables, pred)
                    for key in set(gold) | set(guessed):
                        delta = gold.get(key, 0.0) - guessed.get(key, 0.0)
                        if delta:
                            self._update(key, delta)
            history.append(correct / total if total else 0.0)
        # finalise averaged weights
        self.averaged = {}
        for key, w in self.weights.items():
            total_w = self._totals[key] + \
                (self._step - self._timestamps[key]) * w
            self.averaged[key] = total_w / max(self._step, 1)
        return history
