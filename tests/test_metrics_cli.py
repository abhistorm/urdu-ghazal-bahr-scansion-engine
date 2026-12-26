import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bahr_scansion.cli import format_scansion, train_default
from bahr_scansion.metrics import (accuracy, boundary_prf, confusion_matrix,
                                   macro_f1, per_class_prf, top_confusions)


def test_accuracy():
    assert accuracy(["a", "b"], ["a", "c"]) == 0.5
    assert accuracy([], []) == 0.0


def test_confusion_matrix():
    cm = confusion_matrix(["a", "b", "b"], ["a", "a", "b"], ["a", "b"])
    assert cm == [[1, 1], [0, 1]]


def test_per_class_prf_perfect():
    prf = per_class_prf(["a", "b"], ["a", "b"], ["a", "b"])
    assert prf["a"]["f1"] == 1.0 and prf["b"]["support"] == 1


def test_macro_f1_range():
    assert macro_f1(["a", "a"], ["a", "b"], ["a", "b"]) < 1.0
    assert macro_f1(["a", "b"], ["a", "b"], ["a", "b"]) == 1.0


def test_boundary_prf_perfect():
    out = boundary_prf([(4, 8)], [(4, 8)])
    assert out == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_boundary_prf_partial():
    out = boundary_prf([(4,)], [(4, 8)])
    assert out["precision"] == 1.0 and out["recall"] == 0.5


def test_top_confusions():
    out = top_confusions(["b", "b", "a"], ["a", "a", "a"])
    assert out[0] == {"gold": "a", "predicted": "b", "count": 2}


def test_cli_format_scansion():
    decoder = train_default(n=800, epochs=3)
    text = format_scansion(
        ["na", "dil", "jaan", "raat"] * 3, decoder)
    assert "meter (bahr):" in text
    assert "taqti" in text
    assert "predicted weights:" in text
