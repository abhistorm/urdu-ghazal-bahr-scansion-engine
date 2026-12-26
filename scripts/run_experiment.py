"""Full experiment: train, tune licence penalties on dev, evaluate on a
held-out-lexicon test set, robustness sweeps, write results.json and
three figures in docs/images/ from the actual run data.

All data is synthetic (generated from arud templates); see README.
Run:  python scripts/run_experiment.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bahr_scansion.decoder import (MeterDecoder, majority_meter,
                                   nearest_template_meter)
from bahr_scansion.features import heuristic_weights
from bahr_scansion.generator import GenParams, generate_corpus
from bahr_scansion.lexicon import build_lexicons
from bahr_scansion.meters import METERS, METER_NAMES
from bahr_scansion.metrics import (accuracy, boundary_prf, confusion_matrix,
                                   macro_f1, per_class_prf, top_confusions)
from bahr_scansion.perceptron import StructuredPerceptron

IMG_DIR = ROOT / "docs" / "images"


def evaluate(decoder: MeterDecoder, verses) -> dict:
    scans = [decoder.scan(v.syllables) for v in verses]
    pred_meter = [s.meter for s in scans]
    gold_meter = [v.meter for v in verses]
    pred_w = "".join(s.weights for s in scans)
    gold_w = "".join(v.weights for v in verses)
    return {
        "meter_accuracy": accuracy(pred_meter, gold_meter),
        "meter_macro_f1": macro_f1(pred_meter, gold_meter, METER_NAMES),
        "weight_accuracy": accuracy(list(pred_w), list(gold_w)),
        "weight_macro_f1": macro_f1(list(pred_w), list(gold_w), ["S", "L"]),
        "exact_verse_scansion": accuracy(
            [s.weights for s in scans], [v.weights for v in verses]),
        "foot_boundary": boundary_prf(
            [s.foot_boundaries for s in scans],
            [v.foot_boundaries for v in verses]),
        "_pred_meter": pred_meter, "_scans": scans,
    }


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    start = time.time()
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    train_lex, heldout_lex = build_lexicons()
    params = GenParams()
    train = generate_corpus(5000, train_lex, seed=101, params=params)
    dev = generate_corpus(500, heldout_lex, seed=202, params=params)
    test = generate_corpus(2000, heldout_lex, seed=303, params=params)

    model = StructuredPerceptron()
    history = model.train(train, epochs=8)

    # tune calibration temperature + licence penalties on dev
    # (held-out lexicon), then freeze for test
    best = None
    for temperature in (4.0, 8.0, 16.0, 32.0, 64.0):
        for p_ls, p_sl in ((0.0, 0.0), (0.15, 0.45), (0.3, 0.9)):
            dec = MeterDecoder(model, p_ls, p_sl,
                               temperature=temperature)
            acc = accuracy([dec.scan(v.syllables).meter for v in dev],
                           [v.meter for v in dev])
            if best is None or acc > best[0]:
                best = (acc, p_ls, p_sl, temperature)
    dev_acc, p_ls, p_sl, temperature = best
    decoder = MeterDecoder(model, p_ls, p_sl, temperature=temperature)
    print(f"dev-tuned temperature {temperature}, licence penalties "
          f"L->S {p_ls}, S->L {p_sl} (dev meter acc {dev_acc:.4f})")

    test_res = evaluate(decoder, test)
    pred_meter, scans = test_res["_pred_meter"], test_res["_scans"]
    gold_meter = [v.meter for v in test]

    # baselines on the same test set
    majority = majority_meter([v.meter for v in train])
    base_nearest = [nearest_template_meter(v.syllables) for v in test]
    heur_w = "".join(heuristic_weights(v.syllables) for v in test)
    gold_w = "".join(v.weights for v in test)
    baselines = {
        "majority_meter": majority,
        "majority_meter_accuracy": accuracy([majority] * len(test),
                                            gold_meter),
        "nearest_template_meter_accuracy": accuracy(base_nearest,
                                                    gold_meter),
        "nearest_template_meter_macro_f1": macro_f1(base_nearest,
                                                    gold_meter,
                                                    METER_NAMES),
        "heuristic_weight_accuracy": accuracy(list(heur_w), list(gold_w)),
        "heuristic_weight_macro_f1": macro_f1(list(heur_w), list(gold_w),
                                              ["S", "L"]),
    }

    # error analysis slices (syllable weight accuracy)
    def slice_acc(flag: str) -> dict:
        out = {}
        for name, want in (("with", True), ("without", False)):
            pairs = [(s.weights[i], v.weights[i])
                     for s, v in zip(scans, test)
                     for i, f in enumerate(getattr(v, flag)) if f == want]
            out[name] = {
                "n_syllables": len(pairs),
                "weight_accuracy": (accuracy([p for p, _ in pairs],
                                             [g for _, g in pairs])
                                    if pairs else None),
            }
        return out

    per_meter = per_class_prf(pred_meter, gold_meter, METER_NAMES)
    error_analysis = {
        "top_confusions": top_confusions(pred_meter, gold_meter),
        "flexible_syllables": slice_acc("flexible"),
        "licence_syllables": slice_acc("licence"),
        "noised_syllables": slice_acc("noised"),
        "worst_meters_by_f1": sorted(
            ({"meter": m, "f1": round(v["f1"], 4),
              "support": v["support"]} for m, v in per_meter.items()),
            key=lambda d: d["f1"])[:4],
    }

    # robustness sweeps on held-out lexicon, frozen model
    licence_rates = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    licence_sweep = []
    for rate in licence_rates:
        p = GenParams(licence_long_to_short=rate,
                       licence_short_to_long=rate * 0.3)
        verses = generate_corpus(800, heldout_lex, seed=404, params=p)
        res = evaluate(decoder, verses)
        licence_sweep.append({"licence_long_to_short": rate,
                              "meter_accuracy": res["meter_accuracy"],
                              "weight_accuracy": res["weight_accuracy"]})
    noise_rates = [0.0, 0.10, 0.20, 0.35, 0.50]
    noise_sweep = []
    for rate in noise_rates:
        p = GenParams(noise_rate=rate)
        verses = generate_corpus(800, heldout_lex, seed=505, params=p)
        res = evaluate(decoder, verses)
        noise_sweep.append({"noise_rate": rate,
                            "meter_accuracy": res["meter_accuracy"],
                            "weight_accuracy": res["weight_accuracy"]})

    results = {
        "data": "synthetic; generated from arud templates, no real verses",
        "lexicon_sizes": {"train": train_lex.sizes(),
                          "heldout": heldout_lex.sizes()},
        "split": {"train_verses": len(train), "dev_verses": len(dev),
                  "test_verses": len(test),
                  "heldout": "test/dev syllable forms disjoint from train"},
        "generation_params": vars(params),
        "training_weight_accuracy_by_epoch": [round(h, 4) for h in history],
        "dev_meter_accuracy_tuned": dev_acc,
        "licence_penalties": {"template_L_surface_S": p_ls,
                              "template_S_surface_L": p_sl},
        "decoder_temperature": temperature,
        "test": strip_private(test_res),
        "baselines": baselines,
        "per_meter": {m: {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in vals.items()}
                      for m, vals in per_meter.items()},
        "error_analysis": error_analysis,
        "robustness_licence": licence_sweep,
        "robustness_noise": noise_sweep,
        "runtime_seconds": round(time.time() - start, 1),
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"test": results["test"], "baselines": baselines},
                     indent=2))

    # ---- figure 1: meter template heatmap ----
    max_len = max(m.length for m in METERS)
    grid = np.full((len(METERS), max_len), np.nan)
    for i, meter in enumerate(METERS):
        for j, w in enumerate(meter.pattern):
            grid[i, j] = 1.0 if w == "L" else 0.0
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.imshow(grid, cmap=matplotlib.colors.ListedColormap(
        ["#f2c14e", "#264653"]), vmin=0, vmax=1, aspect="auto")
    for i, meter in enumerate(METERS):
        for j, w in enumerate(meter.pattern):
            ax.text(j, i, w, ha="center", va="center", fontsize=8,
                    color="white" if w == "L" else "#264653")
        for b in meter.foot_boundaries:
            ax.plot([b - 0.5, b - 0.5], [i - 0.5, i + 0.5],
                    color="white", lw=2)
    ax.set_yticks(range(len(METERS)),
                  [f"{m.name} ({m.length})" for m in METERS])
    ax.set_xlabel("syllable position in hemistich template "
                  "(white ticks = foot boundaries)")
    ax.set_title("Bahr templates: long (L, dark) / short (S, amber) weights")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "meter_templates.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: confusion matrix (row-normalised) ----
    cm = np.array(confusion_matrix(pred_meter, gold_meter, METER_NAMES),
                  dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(METER_NAMES)), METER_NAMES, rotation=45,
                  ha="left")
    ax.set_yticks(range(len(METER_NAMES)), METER_NAMES)
    ax.set_xlabel("predicted meter")
    ax.set_ylabel("true meter")
    ax.set_title(f"Meter confusion on held-out-lexicon test "
                 f"(acc {test_res['meter_accuracy']:.3f}, n={len(test)})")
    for i in range(len(METER_NAMES)):
        for j in range(len(METER_NAMES)):
            if cm_norm[i, j] > 0.02:
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center",
                        va="center", fontsize=7,
                        color="white" if cm_norm[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="row fraction")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: robustness sweeps ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    axes[0].plot([r["licence_long_to_short"] for r in licence_sweep],
                 [r["meter_accuracy"] for r in licence_sweep],
                 "o-", label="meter accuracy")
    axes[0].plot([r["licence_long_to_short"] for r in licence_sweep],
                 [r["weight_accuracy"] for r in licence_sweep],
                 "s--", label="syllable-weight accuracy")
    axes[0].set_xlabel("licence rate (long position realised short)")
    axes[0].set_title("Robustness to poetic licence (zihaf)")
    axes[1].plot([r["noise_rate"] for r in noise_sweep],
                 [r["meter_accuracy"] for r in noise_sweep],
                 "o-", label="meter accuracy")
    axes[1].plot([r["noise_rate"] for r in noise_sweep],
                 [r["weight_accuracy"] for r in noise_sweep],
                 "s--", label="syllable-weight accuracy")
    axes[1].set_xlabel("orthographic noise rate (long vowel written short)")
    axes[1].set_title("Robustness to transliteration noise")
    for ax in axes:
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("accuracy (held-out lexicon)")
    fig.tight_layout()
    fig.savefig(IMG_DIR / "robustness.png", dpi=150)
    plt.close(fig)
    print(f"wrote results.json and 3 figures in "
          f"{time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
