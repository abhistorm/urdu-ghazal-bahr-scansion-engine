import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bahr_scansion.features import heuristic_weight, syllable_features
from bahr_scansion.lexicon import (build_lexicons, collapse_long_vowel,
                                   has_long_vowel)
from bahr_scansion.meters import FEET, METERS, METER_BY_NAME, pattern_distance


def test_twelve_meters():
    assert len(METERS) == 12


def test_meter_names_unique():
    assert len({m.name for m in METERS}) == len(METERS)


def test_patterns_only_ls():
    for m in METERS:
        assert set(m.pattern) <= {"L", "S"}
        assert m.length == len(m.pattern)


def test_hazaj_pattern():
    assert METER_BY_NAME["hazaj"].pattern == "SLLL" * 3


def test_ramal_pattern():
    assert METER_BY_NAME["ramal"].pattern == "LSLL" * 3


def test_mutaqarib_pattern():
    assert METER_BY_NAME["mutaqarib"].pattern == "SLL" * 4


def test_khafif_feet():
    assert METER_BY_NAME["khafif"].feet == (
        "fa'ilatun", "mustaf'ilun", "fa'ilatun")


def test_foot_boundaries_hazaj():
    assert METER_BY_NAME["hazaj"].foot_boundaries == (4, 8)


def test_foot_boundaries_within_length():
    for m in METERS:
        assert all(0 < b < m.length for b in m.foot_boundaries)
        assert len(m.foot_boundaries) == len(m.feet) - 1


def test_feet_patterns_valid():
    for name, pattern in FEET.items():
        assert set(pattern) <= {"L", "S"} and len(pattern) >= 3


def test_pattern_distance_identical():
    assert pattern_distance("SLLL", "SLLL") == 0


def test_pattern_distance_hamming():
    assert pattern_distance("SLLL", "LSLL") == 2


def test_pattern_distance_levenshtein():
    assert pattern_distance("SLL", "SLLL") == 1


def test_lexicon_split_disjoint():
    train, held = build_lexicons()
    for a, b in ((train.short, held.short), (train.long, held.long),
                 (train.flexible, held.flexible)):
        assert not (set(a) & set(b))
        assert a and b


def test_lexicon_split_deterministic():
    assert build_lexicons() == build_lexicons()


def test_short_forms_are_open_cv():
    train, _ = build_lexicons()
    for form in train.short:
        assert form[-1] in "aiu"
        assert not has_long_vowel(form)


def test_long_forms_have_long_vowel_or_coda():
    train, _ = build_lexicons()
    for form in train.long:
        assert has_long_vowel(form) or form[-1] not in "aeiou"


def test_flexible_forms_end_weak():
    train, _ = build_lexicons()
    for form in train.flexible:
        assert form.endswith("h") or form.endswith("e")


def test_collapse_long_vowel():
    assert collapse_long_vowel("jaan") == "jan"
    assert collapse_long_vowel("dil") == "dil"
    assert collapse_long_vowel("meera") == "mira"


def test_has_long_vowel():
    assert has_long_vowel("raat") and has_long_vowel("dil") is False


def test_heuristic_weights():
    assert heuristic_weight("na") == "S"
    assert heuristic_weight("dil") == "L"
    assert heuristic_weight("jaa") == "L"
    assert heuristic_weight("kah") == "L"  # naive rule: weak h counts long


def test_features_long_vowel_and_coda():
    feats = syllable_features("raat", 0, 3)
    assert feats["long_vowel"] == 1.0
    assert feats["has_coda"] == 1.0
    assert feats["verse_initial"] == 1.0


def test_features_flexible_markers():
    assert "ends_weak_h" in syllable_features("kah")
    assert "ends_izafat_e" in syllable_features("dile")


def test_features_final_position():
    assert "verse_final" in syllable_features("na", 2, 3)
    assert "verse_final" not in syllable_features("na", 0, 3)
