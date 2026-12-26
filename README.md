# Urdu Ghazal Bahr Scansion Engine

A from-scratch scansion engine for Urdu ghazal meter (*bahr*): given a verse
as Roman-transliterated syllables, it predicts the long/short weight of every
syllable, identifies which of 12 classical bahrs the verse is in, and segments
it into feet (*taqti*).

> **Synthetic-data disclaimer.** Every verse, syllable and number in this
> repository is **generated** from classical arud templates by the code here.
> No real Urdu poetry (copyrighted or otherwise) is used, and the results say
> nothing about performance on real ghazals. This is a controlled study of the
> scansion problem structure: ambiguous syllables, poetic licence and
> transliteration noise.

## Results (held-out lexicon test, n = 2,000 verses)

Test verses are built from syllable **forms never seen in training** (the
lexicon is split into disjoint train / held-out inventories), so the model
must generalise from syllable shape, not memorise forms. Full numbers in
[`results.json`](results.json), produced by `scripts/run_experiment.py`
(runtime ≈ 67 s).

| Metric | This model | Baseline |
|---|---|---|
| Meter accuracy (12 bahrs) | **0.975** | 0.832 nearest-template, 0.080 majority |
| Meter macro-F1 | **0.975** | 0.831 nearest-template |
| Syllable-weight accuracy | **0.955** | 0.934 heuristic rule |
| Syllable-weight macro-F1 | **0.953** | 0.931 heuristic rule |
| Foot-boundary F1 (taqti) | **0.993** | — |
| Exact whole-verse scansion | 0.569 | — |

Robustness (frozen model, held-out lexicon, 800 verses per point): meter
accuracy stays at 0.970 even when 50% of long vowels are written short
(transliteration noise), and degrades gracefully under poetic licence —
0.998 at licence rate 0, 0.976 at 0.10, 0.933 at 0.20, 0.871 at 0.30
(long template positions realised short).

![Bahr templates](docs/images/meter_templates.png)

![Meter confusion matrix](docs/images/confusion_matrix.png)

![Robustness sweeps](docs/images/robustness.png)

## Background: arud in one paragraph

Classical Urdu/Persian/Arabic prosody (*ilm-e-arud*) describes a verse line
as a sequence of feet (*arkan*, e.g. *mafa'ilun*, *fa'ilatun*,
*mustaf'ilun*), each foot a fixed pattern of short (S) and long (L)
syllables. A *bahr* is a named arrangement of feet: hazaj is
*mafa'ilun* × 3 (`SLLL SLLL SLLL`), ramal is *fa'ilatun* × 3
(`LSLL LSLL LSLL`), and so on. Scansion (*taqti*) means recovering the
weight sequence and foot boundaries of a line and naming its bahr. Two
things make it non-trivial: some syllables are **flexible** (a syllable
ending in weak *-h*, or izafat-like final *-e*, can count short or long
depending on the meter), and poets use **licence** (*zihaf*) — sanctioned
deviations, most commonly a long position realised short.

## How the synthetic corpus is built

- **12 bahrs** (hazaj, ramal, rajaz, mutaqarib, khafif, kamil, tawil, basit,
  madid, wafir, sari, muzari) as hemistich-length foot templates of
  11–16 syllables (`bahr_scansion/meters.py`). This is a deliberate
  simplification of full arud.
- **Synthetic lexicon** of Roman-transliterated syllable forms generated
  combinatorially (`bahr_scansion/lexicon.py`): short CV (`na`, `mi`), long
  CVV/CVC/CVVC (`jaa`, `dil`, `raat`), and flexible CVh / Ce (`kah`, `de`).
  Train inventory: 45 short / 1,061 long / 62 flexible forms; held-out
  inventory: 24 / 572 / 33 disjoint forms.
- **Verse generation** (`bahr_scansion/generator.py`): each template
  position is realised by a sampled syllable, with
  - asymmetric licence: long positions shorten with p = 0.10, short
    positions lengthen with p = 0.03 (zihaf-like);
  - flexible syllables with p = 0.14 (surface form does not decide weight);
  - orthographic noise with p = 0.10 (a long vowel written short,
    `jaan` → `jan`).
- **Split:** 5,000 train verses (train lexicon), 500 dev + 2,000 test verses
  (held-out lexicon). Decoder hyper-parameters are tuned on dev only.

## Method (all from scratch, NumPy/Matplotlib only for the experiment)

1. **Syllable-weight sequence labelling** — an averaged **structured
   perceptron** (`bahr_scansion/perceptron.py`) with manual Viterbi
   decoding. Local features describe syllable *shape* (CV-shape, long
   vowel, coda, weak final *-h*, izafat *-e*, position), plus transition
   features between consecutive weights. Shape features matter: an earlier
   version with identity-like suffix features memorised the training
   lexicon and collapsed on held-out short forms; the shape-based model
   generalises (weight accuracy 0.955 vs 0.934 for the heuristic rule).
2. **Meter classification** — **Viterbi alignment** of the syllables
   against every bahr template (`bahr_scansion/decoder.py`): match /
   insertion / deletion operations, where a match scores the
   temperature-scaled log-softmax of the perceptron's local scores for the
   template weight. The temperature (tuned on dev: T = 32, dev meter
   accuracy 0.974) calibrates the perceptron's over-confident margins;
   without it, one licence syllable vetoes the true meter. An asymmetric
   licence penalty was also in the dev grid, but dev tuning selected
   penalty 0 — the soft scores already absorb licence, and the extra
   penalty double-counts it. The winning alignment's backtrace gives the
   foot segmentation.
3. **Baselines:** majority meter; nearest-template (heuristic weights —
   long vowel or coda ⇒ L — matched to the closest template by pattern
   distance); the heuristic weight rule itself.

## Error analysis and limitations

- **Flexible syllables are the hard core:** weight accuracy 0.701 on
  flexible syllables (n = 3,630) vs 0.996 on canonical ones. Their surface
  form genuinely does not decide the weight; context recovers most but not
  all. Licence syllables: 0.900. Noised syllables: 0.874.
- **Confusions concentrate in same-length bahrs:** khafif → ramal (14),
  ramal → khafif (9), khafif → mutaqarib (5). Khafif is the worst meter
  (F1 0.890), then ramal (0.911). Meters with a unique template length
  (sari 11, wafir 13, kamil 15, muzari 16) score F1 1.000 — verse length is
  itself a legitimate cue, but it flatters the headline number; the
  same-length 12-syllable group is the honest hard case.
- **Exact whole-verse scansion is only 0.569** despite 0.955 per-syllable
  accuracy: one flexible syllable wrong anywhere breaks the verse.
- The generator has no insertions/deletions of syllables, no word
  boundaries, no real phonology (aspiration, nasalisation, Urdu script),
  and templates are simplified hemistichs. Real ghazal scansion would need
  a real corpus and would score lower. Nothing here should be quoted as
  real-Urdu performance.

## How to run

```bash
pip install -r requirements.txt

# full experiment: trains, tunes on dev, evaluates, writes results.json
# and the three figures in docs/images/  (~70 s)
python scripts/run_experiment.py

# scan a generated example, or your own syllables
python -m bahr_scansion.cli --demo
python -m bahr_scansion.cli "nu nar chu ghas khub kas fi ma noot ru pur"

# tests (50 tests)
python -m pytest tests/ -q
```

Example output:

```
verse (synthetic syllables): nu nar chu ghas khub kas fi ma noot ru pur
predicted weights:            SLSLLLSSLSL
meter (bahr):                 sari  (mustaf'ilun x2 fa'ilun)
template pattern:             LLSLLLSLLSL
taqti (foot segmentation):    nu nar chu ghas | khub kas fi ma | noot ru pur
alignment score (total):      -5.825
```

## Project layout

```
bahr_scansion/
  meters.py      12 bahr templates, feet, foot boundaries
  lexicon.py     synthetic syllable inventories, disjoint split
  generator.py   verse generation (licence, flexible, noise)
  features.py    syllable-shape features + heuristic baseline
  perceptron.py  averaged structured perceptron + Viterbi
  decoder.py     Viterbi-alignment meter decoding + baselines
  metrics.py     accuracy / F1 / confusion / boundary metrics
  cli.py         command-line scansion demo
scripts/run_experiment.py   end-to-end experiment, figures, results.json
tests/           50 tests (meters, lexicon, generator, model, metrics, CLI)
docs/images/     figures from the actual experiment run
results.json     exact metrics from the run reported above
```

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Abhinav Gupta.
