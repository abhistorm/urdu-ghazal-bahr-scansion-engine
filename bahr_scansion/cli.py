"""Command-line scansion demo.

Usage:
    python -m bahr_scansion.cli "dil jaan na mi su raat ..."
    python -m bahr_scansion.cli --demo

Trains the model on a freshly generated synthetic corpus (a few seconds)
and scans the given space-separated Roman-transliterated syllables.
"""
from __future__ import annotations

import argparse
import sys

from .decoder import MeterDecoder
from .generator import generate_corpus
from .lexicon import build_lexicons
from .meters import METER_BY_NAME
from .perceptron import StructuredPerceptron


def train_default(n: int = 4000, epochs: int = 8) -> MeterDecoder:
    train_lex, _ = build_lexicons()
    corpus = generate_corpus(n, train_lex, seed=101)
    model = StructuredPerceptron()
    model.train(corpus, epochs=epochs)
    return MeterDecoder(model)


def format_scansion(syllables: list[str], decoder: MeterDecoder) -> str:
    result = decoder.scan(syllables)
    meter = METER_BY_NAME[result.meter]
    feet, pos = [], 0
    for foot in meter.feet:
        from .meters import FEET
        size = len(FEET[foot])
        feet.append(" ".join(syllables[pos:pos + size]))
        pos += size
    lines = [
        f"verse (synthetic syllables): {' '.join(syllables)}",
        f"predicted weights:            {result.weights}",
        f"meter (bahr):                 {result.meter}  ({meter.gloss})",
        f"template pattern:             {result.pattern}",
        f"taqti (foot segmentation):    {' | '.join(feet)}",
        f"alignment score (total):      {result.score:.3f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verse", nargs="?", default=None,
                        help="space-separated syllables in Roman script")
    parser.add_argument("--demo", action="store_true",
                        help="scan a generated example verse")
    args = parser.parse_args(argv)
    decoder = train_default()
    if args.demo or not args.verse:
        _, heldout = build_lexicons()
        example = generate_corpus(1, heldout, seed=999)[0]
        print(format_scansion(example.syllables, decoder))
        print(f"(generated example; true meter: {example.meter}, "
              f"true weights: {example.weights})")
    else:
        print(format_scansion(args.verse.split(), decoder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
