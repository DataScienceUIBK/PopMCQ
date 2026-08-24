"""PopMCQ: a popularity-controlled MCQ benchmark, and PopDebias, an
inference-time popularity-prior correction.

Reference implementation for the paper
"Large Language Models Systematically Favor Popular Options:
 Evidence and Mitigation Across MCQs".
"""
__version__ = "1.0.0"

from .metrics import (
    accuracy, spearman_correctness_popularity, hpsr, pop_gap,
    expected_calibration_error, item_metrics, aggregate_metrics,
)
from .popdebias import PopDebias, PopDebiasConfig
from .baselines import argmax_pop, argmin_pop, random_choice, pride_debias
from .predictions import load_predictions, load_records

__all__ = [
    "accuracy", "spearman_correctness_popularity", "hpsr", "pop_gap",
    "expected_calibration_error", "item_metrics", "aggregate_metrics",
    "PopDebias", "PopDebiasConfig",
    "argmax_pop", "argmin_pop", "random_choice", "pride_debias",
    "load_predictions", "load_records",
]
