"""Urdu ghazal bahr (meter) scansion engine on synthetic data.

Structured perceptron syllable-weight labelling + Viterbi alignment meter
decoding, implemented from scratch.  All data is generated from classical
arud templates; no real verses are used and no claim is made about real
Urdu poetry.
"""
from .decoder import MeterDecoder, Scansion, majority_meter, nearest_template_meter
from .generator import GenParams, Verse, generate_corpus, generate_verse
from .lexicon import Lexicon, build_lexicons
from .meters import METERS, METER_BY_NAME, METER_NAMES, Meter
from .perceptron import StructuredPerceptron

__all__ = [
    "METERS", "METER_BY_NAME", "METER_NAMES", "Meter",
    "Lexicon", "build_lexicons",
    "GenParams", "Verse", "generate_corpus", "generate_verse",
    "StructuredPerceptron", "MeterDecoder", "Scansion",
    "majority_meter", "nearest_template_meter",
]
__version__ = "1.0.0"
