"""Intervals for the few numbers that the reports quote: paired folds and AUC on a small test set."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import stats


class Interval(NamedTuple):
    """An estimate with its 95 % interval."""

    value: float
    low: float
    high: float


def paired_difference(new: list[float], base: list[float], level: float = 0.95, corrected: bool = True) -> Interval:
    """Mean difference between two models scored on the same K folds, with a t interval.

    Two folds share most of their training studies, so their scores are not independent and the usual
    interval is too narrow. The correction of Nadeau and Bengio (2003) replaces the factor 1/K by
    1/K + n_validation/n_training, which for K folds is 1/K + 1/(K - 1).
    """
    if len(new) != len(base):
        raise ValueError("both models need a score for every fold")
    diff = np.asarray(new, dtype=float) - np.asarray(base, dtype=float)
    k = len(diff)
    factor = 1 / k + (1 / (k - 1) if corrected else 0.0)
    half = stats.t.ppf((1 + level) / 2, k - 1) * diff.std(ddof=1) * math.sqrt(factor)
    return Interval(float(diff.mean()), float(diff.mean() - half), float(diff.mean() + half))


def auc_interval(auc: float, n_positive: int, n_negative: int, level: float = 0.95) -> Interval:
    """Interval of one ROC-AUC from the class counts alone (Hanley and McNeil, 1982).

    Needs no predictions, so it can be computed for results that were logged without them.
    """
    if not 0 <= auc <= 1 or min(n_positive, n_negative) < 1:
        raise ValueError("auc must lie in [0, 1] and both classes must be present")
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    variance = (auc * (1 - auc) + (n_positive - 1) * (q1 - auc**2) + (n_negative - 1) * (q2 - auc**2)) / (
        n_positive * n_negative)
    half = stats.norm.ppf((1 + level) / 2) * math.sqrt(max(variance, 0.0))
    return Interval(auc, max(0.0, auc - half), min(1.0, auc + half))
