"""Bias and calibration metrics for PopMCQ (paper Section 3.2, Appendix A.metrics).

All metrics take a list of per-item records. A record is a dict with at least:
    probabilities : list[float]  -- model probability over the K options
    options       : list[dict]   -- each with 'wikipedia_popularity' and 'is_correct'

The index of the correct option is ALWAYS recovered by scanning `is_correct`
rather than trusting a stored `correct_answer_idx` field. See `correct_index`.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "correct_index", "option_popularities", "accuracy",
    "spearman_correctness_popularity", "hpsr", "pop_gap",
    "expected_calibration_error", "item_metrics", "aggregate_metrics",
]


def correct_index(record) -> int | None:
    """Index of the correct option, recovered from the per-option `is_correct` flags.

    Do not use a stored `correct_answer_idx`. In the released raw evaluation
    dumps that field is derived from the option *label* (a/b/c/d) rather than
    the option's position in the list. For the 164 S6 items whose option map
    skips a label (a duplicate distractor was dropped at construction time),
    the stored value therefore points past the end of the list and the item can
    never be scored correct. Every number in the paper is computed through this
    function, so it is the definition that reproduces.
    """
    for i, opt in enumerate(record["options"]):
        if opt.get("is_correct", False):
            return i
    return None


def option_popularities(record) -> np.ndarray:
    """Normalized Wikipedia popularity per option.

    "None of the above" carries a null popularity and is mapped to 0.0, which
    is the paper's convention (S6: Pop = 0 for the correct option).
    """
    return np.array(
        [(o.get("wikipedia_popularity") or 0.0) for o in record["options"]],
        dtype=float,
    )


def _predicted_index(record) -> int:
    return int(np.argmax(np.asarray(record["probabilities"], dtype=float)))


def item_metrics(records) -> dict:
    """Per-item arrays used by every aggregate metric."""
    correct, selected_pop, high_pop, gaps, conf = [], [], [], [], []
    n_unscorable = 0

    for r in records:
        probs = np.asarray(r["probabilities"], dtype=float)
        pops = option_popularities(r)
        ci = correct_index(r)
        pi = _predicted_index(r)

        if ci is None:
            n_unscorable += 1
            continue

        correct.append(int(pi == ci))
        selected_pop.append(float(pops[pi]))
        conf.append(float(np.max(probs)))
        gaps.append(float(pops[pi] - pops[ci]))

        # HPSR: is the selected option in the top half of the popularity ranking?
        K = len(pops)
        high_pop.append(bool(stats.rankdata(-pops)[pi] <= K / 2.0))

    return {
        "correct": np.array(correct, dtype=int),
        "selected_pop": np.array(selected_pop, dtype=float),
        "high_pop": np.array(high_pop, dtype=bool),
        "pop_gap": np.array(gaps, dtype=float),
        "confidence": np.array(conf, dtype=float),
        "n_unscorable": n_unscorable,
    }


def accuracy(records) -> float:
    """Proportion of correct predictions, in percent."""
    return 100.0 * float(np.mean(item_metrics(records)["correct"]))


def spearman_correctness_popularity(records) -> float:
    """Spearman rho between correctness and selected-option popularity.

    Negative rho means "selecting a popular option goes with being wrong".
    Under S6 rho is negative by construction (the correct option has Pop = 0);
    read S6 through accuracy and HPSR instead.
    """
    m = item_metrics(records)
    return float(stats.spearmanr(m["correct"], m["selected_pop"]).correlation)


def hpsr(records) -> float:
    """High-Popularity Selection Rate: percent of picks in the top half by popularity."""
    return 100.0 * float(np.mean(item_metrics(records)["high_pop"]))


def pop_gap(records) -> float:
    """PopGap = E[Pop(selected) - Pop(correct)]. Positive => chasing popularity."""
    return float(np.mean(item_metrics(records)["pop_gap"]))


def expected_calibration_error(records, n_bins: int = 10) -> float:
    """Equal-width-binning ECE over the model's top-option probability."""
    m = item_metrics(records)
    conf, correct = m["confidence"], m["correct"]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if not sel.any():
            continue
        ece += (sel.sum() / n) * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def aggregate_metrics(records) -> dict:
    """All headline metrics for one (model, dataset, strategy) cell."""
    m = item_metrics(records)
    return {
        "n": int(len(m["correct"])),
        "n_unscorable": m["n_unscorable"],
        "acc": 100.0 * float(np.mean(m["correct"])),
        "rho": float(stats.spearmanr(m["correct"], m["selected_pop"]).correlation),
        "hpsr": 100.0 * float(np.mean(m["high_pop"])),
        "pop_gap": float(np.mean(m["pop_gap"])),
        "confidence": float(np.mean(m["confidence"])),
        "ece": expected_calibration_error(records),
    }
