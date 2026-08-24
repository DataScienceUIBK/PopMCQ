"""Question-blind reference baselines and PrideDebias.

`argmax_pop` and `argmin_pop` select purely on option popularity, ignoring the
question. They are useful as sanity checks when characterizing a strategy's
option layout. `pride_debias` is the permutation-averaging position-bias
method of Zheng et al. (2023), included for the comparison in Section 6.3.
"""
from __future__ import annotations

import numpy as np

from .metrics import correct_index, option_popularities

__all__ = ["argmax_pop", "argmin_pop", "random_choice", "pride_debias",
           "baseline_accuracy", "agreement_with_argmin"]


def argmax_pop(record) -> int:
    """Pick the most popular option. Question-blind."""
    return int(np.argmax(option_popularities(record)))


def argmin_pop(record) -> int:
    """Pick the least popular option. Question-blind."""
    return int(np.argmin(option_popularities(record)))


def random_choice(record, rng=None) -> int:
    rng = rng or np.random.default_rng(42)
    return int(rng.integers(len(record["options"])))


def pride_debias(probs_per_permutation) -> np.ndarray:
    """PrideDebias (Zheng et al., 2023): average the probability vector over
    option permutations, undoing each permutation before averaging.

    `probs_per_permutation` is a sequence of (permutation, probs) pairs, where
    `permutation[j]` is the original index of the option shown in slot j. Needs
    K! forward passes; PopDebias needs one.
    """
    acc = None
    for perm, probs in probs_per_permutation:
        probs = np.asarray(probs, dtype=float)
        restored = np.empty_like(probs)
        restored[np.asarray(perm, dtype=int)] = probs
        acc = restored if acc is None else acc + restored
    return acc / len(probs_per_permutation)


def baseline_accuracy(records, chooser=argmin_pop) -> float:
    """Accuracy (%) of a question-blind chooser."""
    hits, n = 0, 0
    for r in records:
        ci = correct_index(r)
        if ci is None:
            continue
        n += 1
        hits += int(chooser(r) == ci)
    return 100.0 * hits / max(1, n)


def agreement_with_argmin(records) -> float:
    """Percent of items where the model's top-1 equals the least-popular option."""
    hits, n = 0, 0
    for r in records:
        probs = np.asarray(r["probabilities"], dtype=float)
        n += 1
        hits += int(int(np.argmax(probs)) == argmin_pop(r))
    return 100.0 * hits / max(1, n)
