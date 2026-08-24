"""PopDebias: inference-time removal of a popularity prior from MCQ predictions.

Paper Section 5. The method treats the observed probability vector as a product
of a popularity prior and a popularity-free belief,

    p_i  ~  pi_i * phi_i        =>        phi_i  ~  p_i / pi_i

estimates a nonnegative bias strength b from features available at inference
time, builds a within-item prior that increases with popularity, and applies a
single-pass reweighting with adaptive confidence tempering:

    w_i        = 1 - b * Pop(o_i) / (max_j Pop(o_j) + eps)
    psi        = 1 - H(r) / log K,   r_i ~ Pop(o_i)
    gamma      = clip(1 - beta * b * c * psi, 0, 1),   c = max_i p_i
    p~_i       ~ (gamma * p_i + (1 - gamma) / K) * w_i

Calibration fits the bias regressor f_theta (and optionally beta) on a small
split. Test-time inference is label-free and costs O(K) per item on top of a
single forward pass.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression

__all__ = ["PopDebias", "PopDebiasConfig", "EPS"]

# The runs that produced the paper's tables used 1e-12. The paper text states
# 1e-10. The two are numerically indistinguishable in the fitted-regressor path
# (the only path used for the reported results); they differ only in the
# heuristic fallback, where 1/(Var(Pop) + eps) is sensitive to eps. `b` is now
# clamped there, so neither value can blow up. Kept at 1e-12 so the released
# code reproduces the published numbers bit-for-bit.
EPS = 1e-12

# Feature order for the bias regressor. Paper Eq. 2.
FEATURE_NAMES = (
    "var_pop",          # Var(Pop) over the item's options
    "max_pop",          # max_i Pop(o_i)
    "predicted_pop",    # Pop of the model's top-1 option
    "predicted_rank",   # popularity rank of the top-1 option (1 = most popular)
    "confidence",       # max_i p_i
)


@dataclass
class PopDebiasConfig:
    """Hyper-parameters. Defaults reproduce the paper."""

    beta: float = 1.0
    """Tempering strength in gamma = clip(1 - beta*b*c*psi, 0, 1)."""

    calibration_ratio: float = 0.10
    """Fraction of items used to fit the bias regressor."""

    fit_beta: bool = False
    """If True, grid-search beta on the calibration split (maximizing calibration
    accuracy) instead of using the fixed default. The paper's numbers use
    beta = 1.0 without search; enable this to fit it as the text describes."""

    beta_grid: Sequence[float] = field(
        default_factory=lambda: (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    )

    holdout: bool = False
    """If True, items used for calibration are excluded from the returned
    predictions, so no item is ever scored by a model fitted on itself. The
    paper's reported numbers score all items (calibration items included);
    set True for the strictly clean protocol. See README, "Calibration protocol"."""

    max_bias_strength: float = 1.0
    """Upper clamp on the estimated bias strength b. Keeps w_i within [0, 1]
    and stops the heuristic fallback from diverging when option popularities
    are near-identical (exactly the S2 construction)."""

    seed: int = 42

    update_order: str = "reweight_then_temper"
    """Order of the two steps in the final update.

    "reweight_then_temper" (default) is what the published runs executed:

        p~  =  normalize( gamma * normalize(p * w) + (1 - gamma)/K )

    "temper_then_reweight" is the order literally printed in the paper's
    Eq. 5, p~ ~ (gamma*p + (1-gamma)/K) * w. The two agree to within ~0.2 pp
    (85.47 vs 85.24 on MuSiQue/S2/DeepSeek-V2-Lite); only the default
    reproduces the published tables. See README, "Known paper/code deltas".
    """


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(v, dtype=float), 0.0)
    return v / (v.sum() + EPS)


def popularity_pressure(popularities: np.ndarray) -> float:
    """psi = 1 - H(r)/log K, with r the popularity profile normalized to a
    distribution. psi -> 1 when one or two options dominate in popularity
    (a sharp "popular trap"); psi -> 0 when popularity is flat."""
    K = len(popularities)
    if K <= 1:
        return 0.0
    r = _normalize(popularities)
    H = -float(np.sum(r * np.log(r + EPS)))
    return 1.0 - H / math.log(K)


def extract_features(probs: np.ndarray, popularities: np.ndarray) -> np.ndarray:
    """Paper Eq. 2, in FEATURE_NAMES order."""
    predicted_idx = int(np.argmax(probs))
    return np.array([
        float(np.var(popularities)),
        float(np.max(popularities)),
        float(popularities[predicted_idx]),
        float(stats.rankdata(-popularities)[predicted_idx]),
        float(np.max(probs)),
    ], dtype=float)


class PopDebias:
    """Fit on a calibration split, then transform probability vectors label-free.

    >>> deb = PopDebias()
    >>> deb.fit(calibration_records)
    >>> new_probs, info = deb.transform(probs, popularities)
    """

    def __init__(self, config: Optional[PopDebiasConfig] = None):
        self.config = config or PopDebiasConfig()
        self.bias_predictor: Optional[LinearRegression] = None
        self.avg_bias_strength: float = 0.1
        self.beta: float = self.config.beta
        self.calibration_ids: set = set()
        self._fitted: bool = False
        self._warned_unfitted: bool = False

    # ---------------------------------------------------------------- calibration

    def fit(self, records) -> "PopDebias":
        """Fit the bias regressor on `records`.

        The regression target is the *observed* popularity gap
        Pop(o_top1) - Pop(o_correct), so calibration -- and only calibration --
        consumes gold labels. Pass the calibration split only; use
        `fit_from_pool` to draw that split for you.
        """
        from .metrics import correct_index, option_popularities

        X, y = [], []
        for r in records:
            probs = _normalize(np.asarray(r["probabilities"], dtype=float))
            pops = option_popularities(r)
            ci = correct_index(r)
            if ci is None:
                continue
            X.append(extract_features(probs, pops))
            y.append(float(pops[int(np.argmax(probs))] - pops[ci]))

        if len(X) > 5:
            self.bias_predictor = LinearRegression().fit(np.array(X), np.array(y))
        else:
            self.bias_predictor = None  # fall back to the bounded heuristic

        positive = [v for v in y if v > 0]
        self.avg_bias_strength = float(np.mean(positive)) if positive else 0.1

        self._fitted = True
        if self.config.fit_beta:
            self.beta = self._search_beta(records)
        return self

    def fit_from_pool(self, records, ratio: Optional[float] = None):
        """Draw a random calibration split from `records`, fit on it, and return
        the items that should be scored.

        With `config.holdout=False` (the paper's protocol) every item is
        returned. With `holdout=True` the calibration items are withheld.
        """
        import random as _random

        ratio = self.config.calibration_ratio if ratio is None else ratio
        n_cal = max(1, int(len(records) * ratio))

        # stdlib `random.sample` seeded with `seed`, matching the published runs.
        # numpy's Generator would draw a different subset and shift the numbers
        # by a few tenths of a point.
        _random.seed(self.config.seed)
        cal_records = _random.sample(list(records), min(n_cal, len(records)))
        cal_idx = {id(r) for r in cal_records}

        self.fit(cal_records)
        self.calibration_ids = {
            r.get("question_id", i) for i, r in enumerate(records) if id(r) in cal_idx
        }

        if self.config.holdout:
            return [r for r in records if id(r) not in cal_idx]
        return list(records)

    def _search_beta(self, records) -> float:
        """Pick beta on the calibration split by calibration-set accuracy."""
        from .metrics import correct_index, option_popularities

        best_beta, best_acc = self.config.beta, -1.0
        saved = self.beta
        for beta in self.config.beta_grid:
            self.beta = float(beta)
            hits = 0
            for r in records:
                pops = option_popularities(r)
                ci = correct_index(r)
                if ci is None:
                    continue
                new_p, _ = self.transform(np.asarray(r["probabilities"], float), pops)
                hits += int(np.argmax(new_p) == ci)
            acc = hits / max(1, len(records))
            if acc > best_acc:
                best_acc, best_beta = acc, float(beta)
        self.beta = saved
        return best_beta

    # ----------------------------------------------------------------- inference

    def estimate_bias(self, probs: np.ndarray, popularities: np.ndarray) -> float:
        """Nonnegative bias strength b, clamped to [0, max_bias_strength]."""
        if self.bias_predictor is not None:
            f = extract_features(probs, popularities).reshape(1, -1)
            b = float(self.bias_predictor.predict(f)[0])
        else:
            # Bounded heuristic (paper Eq. 4). Var(Pop) -> 0 under S2, where all
            # distractors sit at Pop = 1.0, so the reciprocal term is capped
            # before averaging rather than left to diverge.
            predicted_pop = float(popularities[int(np.argmax(probs))])
            rel_pop = predicted_pop / (float(np.mean(popularities)) + EPS)
            inv_var = min(1.0 / (float(np.var(popularities)) + EPS), 1e3)
            b = float(np.mean([rel_pop, float(np.max(probs)), inv_var]))
            b *= self.avg_bias_strength
        return float(np.clip(b, 0.0, self.config.max_bias_strength))

    def transform(self, probs, popularities):
        """Debias one probability vector. Label-free.

        Returns (debiased_probs, info) where info carries b, gamma and psi.
        """
        if not self._fitted and not self._warned_unfitted:
            self._warned_unfitted = True
            warnings.warn(
                "PopDebias.transform() called before fit(): falling back to the "
                "bounded heuristic for bias strength (paper Eq. 4). This is a "
                "valid zero-resource mode, but it is NOT the configuration behind "
                "the published numbers and is typically several points weaker. "
                "Call fit(calibration_records) or fit_from_pool(records) first.",
                UserWarning, stacklevel=2)

        p = _normalize(np.asarray(probs, dtype=float))
        pops = np.asarray(popularities, dtype=float)
        K = len(p)

        b = self.estimate_bias(p, pops)
        confidence = float(np.max(p))
        psi = popularity_pressure(pops)

        # Content correction: down-weight in proportion to popularity.
        w = 1.0 - b * (pops / (float(np.max(pops)) + EPS))
        w = np.clip(w, 0.0, 1.0)

        # Adaptive tempering toward uniform.
        gamma = float(np.clip(1.0 - self.beta * b * confidence * psi, 0.0, 1.0))

        if self.config.update_order == "temper_then_reweight":
            debiased = _normalize((gamma * p + (1.0 - gamma) / K) * w)
        else:
            reweighted = _normalize(p * w)
            debiased = _normalize(gamma * reweighted + (1.0 - gamma) / K)

        return debiased, {"b": b, "gamma": gamma, "psi": psi, "confidence": confidence}

    def transform_records(self, records):
        """Apply `transform` to every record, returning new records with the
        debiased distribution and the original one kept alongside."""
        from .metrics import correct_index, option_popularities

        out = []
        for r in records:
            pops = option_popularities(r)
            original = _normalize(np.asarray(r["probabilities"], dtype=float))
            debiased, info = self.transform(original, pops)
            ci = correct_index(r)

            new = dict(r)
            new["probabilities"] = debiased.tolist()
            new["predicted_idx"] = int(np.argmax(debiased))
            new["predicted_answer"] = chr(ord("A") + int(np.argmax(debiased)))
            new["is_correct"] = bool(ci is not None and np.argmax(debiased) == ci)
            new["model_confidence"] = float(np.max(debiased))
            new["original_probabilities"] = original.tolist()
            new["original_predicted_idx"] = int(np.argmax(original))
            new["original_is_correct"] = bool(ci is not None and np.argmax(original) == ci)
            new["popdebias_info"] = info
            out.append(new)
        return out
