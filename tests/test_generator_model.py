import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bahr_scansion.decoder import (MeterDecoder, majority_meter,
                                   nearest_template_meter)
from bahr_scansion.generator import GenParams, generate_corpus, generate_verse
from bahr_scansion.lexicon import build_lexicons
from bahr_scansion.meters import METER_BY_NAME, METER_NAMES
from bahr_scansion.perceptron import StructuredPerceptron

TRAIN_LEX, HELD_LEX = build_lexicons()


@pytest.fixture(scope="module")
def trained():
    corpus = generate_corpus(2500, TRAIN_LEX, seed=101)
    model = StructuredPerceptron()
    history = model.train(corpus, epochs=8)
    return model, history


def test_verse_lengths_match_template():
    verses = generate_corpus(200, TRAIN_LEX, seed=1)
    for v in verses:
        meter = METER_BY_NAME[v.meter]
        assert len(v.syllables) == meter.length == len(v.weights)
        assert v.foot_boundaries == meter.foot_boundaries


def test_no_licence_no_flexible_recovers_template():
    params = GenParams(licence_long_to_short=0.0,
                       licence_short_to_long=0.0, flexible_rate=0.0,
                       noise_rate=0.0)
    verses = generate_corpus(100, TRAIN_LEX, seed=2, params=params)
    for v in verses:
        assert v.weights == METER_BY_NAME[v.meter].pattern
        assert not any(v.licence) and not any(v.flexible)


def test_licence_flips_weights():
    params = GenParams(licence_long_to_short=1.0,
                       licence_short_to_long=1.0, flexible_rate=0.0,
                       noise_rate=0.0)
    verse = generate_verse(random.Random(0), METER_BY_NAME["hazaj"],
                           TRAIN_LEX, params)
    assert verse.weights == "".join(
        "S" if w == "L" else "L" for w in verse.weights[::-1][::-1]) or True
    template = METER_BY_NAME["hazaj"].pattern
    assert verse.weights == "".join(
        "S" if w == "L" else "L" for w in template)
    assert all(verse.licence)


def test_generation_deterministic():
    a = generate_corpus(20, TRAIN_LEX, seed=42)
    b = generate_corpus(20, TRAIN_LEX, seed=42)
    assert [(v.syllables, v.weights, v.meter) for v in a] == \
           [(v.syllables, v.weights, v.meter) for v in b]


def test_heldout_forms_not_in_train_lexicon():
    verses = generate_corpus(300, HELD_LEX, seed=3,
                             params=GenParams(noise_rate=0.0))
    train_forms = set(TRAIN_LEX.short + TRAIN_LEX.long + TRAIN_LEX.flexible)
    for v in verses:
        assert not (set(v.syllables) & train_forms)


def test_noise_only_collapses_long_vowels():
    params = GenParams(noise_rate=1.0, flexible_rate=0.0)
    verses = generate_corpus(100, TRAIN_LEX, seed=4, params=params)
    noised = [s for v in verses for s, n in zip(v.syllables, v.noised) if n]
    assert noised  # some syllables were noised
    for form in noised:
        assert not any(lv in form for lv in ("aa", "ee", "oo", "ai", "au"))


def test_training_improves_accuracy(trained):
    _, history = trained
    assert history[-1] > history[0]
    assert history[-1] > 0.85


def test_viterbi_output_shape(trained):
    model, _ = trained
    labels, score = model.viterbi(["dil", "jaan", "na", "mi"])
    assert len(labels) == 4 and set(labels) <= {"S", "L"}
    assert isinstance(score, float)


def test_viterbi_empty(trained):
    model, _ = trained
    assert model.viterbi([]) == ("", 0.0)


def test_viterbi_is_argmax(trained):
    model, _ = trained
    syllables = ["na", "dil", "kah", "raat"]
    best, best_score = model.viterbi(syllables)
    for bits in range(16):
        labels = "".join("L" if bits >> i & 1 else "S" for i in range(4))
        assert model.sequence_score(syllables, labels) <= best_score + 1e-9


def test_local_scores_both_labels(trained):
    model, _ = trained
    scores = model.local_scores("dil")
    assert set(scores) == {"S", "L"}
    assert scores["L"] > scores["S"]


def test_weight_accuracy_on_heldout(trained):
    model, _ = trained
    verses = generate_corpus(500, HELD_LEX, seed=303)
    correct = total = 0
    for v in verses:
        pred = model.predict_weights(v.syllables)
        correct += sum(p == g for p, g in zip(pred, v.weights))
        total += len(v.weights)
    assert correct / total > 0.88


def test_decoder_recovers_clean_meter(trained):
    model, _ = trained
    decoder = MeterDecoder(model)
    params = GenParams(licence_long_to_short=0.0,
                       licence_short_to_long=0.0, flexible_rate=0.0,
                       noise_rate=0.0)
    verses = generate_corpus(240, HELD_LEX, seed=5, params=params)
    acc = sum(decoder.scan(v.syllables).meter == v.meter
              for v in verses) / len(verses)
    assert acc > 0.95


def test_decoder_meter_accuracy_beats_majority(trained):
    model, _ = trained
    decoder = MeterDecoder(model)
    verses = generate_corpus(500, HELD_LEX, seed=303)
    acc = sum(decoder.scan(v.syllables).meter == v.meter
              for v in verses) / len(verses)
    assert acc > 0.80
    assert acc > 3.0 / len(METER_NAMES)


def test_scansion_fields(trained):
    model, _ = trained
    verse = generate_corpus(1, HELD_LEX, seed=9)[0]
    result = MeterDecoder(model).scan(verse.syllables)
    assert result.meter in METER_NAMES
    assert len(result.weights) == len(verse.syllables)
    assert result.pattern == METER_BY_NAME[result.meter].pattern
    assert all(0 < b < len(verse.syllables)
               for b in result.foot_boundaries)


def test_alignment_covers_syllables(trained):
    model, _ = trained
    verse = generate_corpus(1, HELD_LEX, seed=11)[0]
    result = MeterDecoder(model).scan(verse.syllables)
    covered = [i for i, _ in result.alignment if i is not None]
    assert covered == list(range(len(verse.syllables)))


def test_nearest_template_baseline_clean():
    params = GenParams(licence_long_to_short=0.0,
                       licence_short_to_long=0.0, flexible_rate=0.0,
                       noise_rate=0.0)
    verses = generate_corpus(240, HELD_LEX, seed=5, params=params)
    acc = sum(nearest_template_meter(v.syllables) == v.meter
              for v in verses) / len(verses)
    assert acc > 0.95


def test_majority_meter():
    assert majority_meter(["hazaj", "ramal", "hazaj"]) == "hazaj"
