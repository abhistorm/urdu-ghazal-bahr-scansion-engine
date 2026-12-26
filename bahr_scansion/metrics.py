"""Evaluation metrics, implemented directly (no sklearn)."""
from __future__ import annotations

from collections import Counter


def accuracy(pred: list, gold: list) -> float:
    if not gold:
        return 0.0
    return sum(p == g for p, g in zip(pred, gold)) / len(gold)


def confusion_matrix(pred: list[str], gold: list[str],
                     labels: list[str]) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for p, g in zip(pred, gold):
        matrix[idx[g]][idx[p]] += 1
    return matrix


def per_class_prf(pred: list[str], gold: list[str],
                  labels: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for lab in labels:
        tp = sum(p == lab and g == lab for p, g in zip(pred, gold))
        fp = sum(p == lab and g != lab for p, g in zip(pred, gold))
        fn = sum(p != lab and g == lab for p, g in zip(pred, gold))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        out[lab] = {"precision": precision, "recall": recall, "f1": f1,
                    "support": tp + fn}
    return out


def macro_f1(pred: list[str], gold: list[str], labels: list[str]) -> float:
    prf = per_class_prf(pred, gold, labels)
    return sum(v["f1"] for v in prf.values()) / len(labels)


def boundary_prf(pred_bounds: list[tuple[int, ...]],
                 gold_bounds: list[tuple[int, ...]]) -> dict[str, float]:
    """Micro precision/recall/F1 over foot-boundary positions."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_bounds, gold_bounds):
        p_set, g_set = set(pred), set(gold)
        tp += len(p_set & g_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}


def top_confusions(pred: list[str], gold: list[str],
                   k: int = 5) -> list[dict]:
    counter = Counter((g, p) for p, g in zip(pred, gold) if p != g)
    return [{"gold": g, "predicted": p, "count": c}
            for (g, p), c in counter.most_common(k)]
