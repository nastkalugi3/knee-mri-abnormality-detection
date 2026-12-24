"""Rank blending of several models ("legs") and its check on the expert-labelled studies.

Every leg gives a table with the index StudyInstanceUID and 12 label columns. For each label the
leg's column is turned into percentile ranks over the studies it predicted; the blend is the weighted
mean of these ranks. ROC-AUC only looks at the order of the studies, so ranks lose nothing that the
metric can see and make legs with differently calibrated probabilities comparable. A study that a leg
did not predict drops that leg (weights are renormalised per study); a study with no leg gets 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from knee_common import LABELS


def flat(**legs: float) -> dict[str, dict[str, float]]:
    """Same weight of a leg for every label: flat(v1=0.4, v2=0.6)."""
    return {leg: {c: float(w) for c in LABELS} for leg, w in legs.items()}


def rank_blend(legs: dict[str, pd.DataFrame], weights: dict[str, dict[str, float]], order: list[str]) -> pd.DataFrame:
    """Weighted mean of per-label percentile ranks; rows in `order`, values in [0, 1]."""
    out = pd.DataFrame({"StudyInstanceUID": list(order)})
    n = len(order)
    for c in LABELS:
        num, den = np.zeros(n), np.zeros(n)
        for name, w_by_label in weights.items():
            w = float(w_by_label.get(c, 0.0))
            if w <= 0 or name not in legs or legs[name] is None:
                continue
            col = pd.to_numeric(legs[name][c], errors="coerce").reindex(order)
            r = col.rank(method="average", pct=True).to_numpy(dtype=float)
            ok = np.isfinite(r)
            num[ok] += w * r[ok]
            den[ok] += w
        out[c] = np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)
    out[LABELS] = out[LABELS].clip(0.0, 1.0).astype(float)
    return out


def macro_auc(y: pd.DataFrame, p: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """Competition metric: ROC-AUC per label, then the mean over the labels that have both classes."""
    per = {}
    for c in LABELS:
        yy = y[c].to_numpy()
        if 0 < yy.sum() < len(yy):
            per[c] = float(roc_auc_score(yy, p[c].to_numpy()))
    return float(np.mean(list(per.values()))), per


def bootstrap_macro(y: pd.DataFrame, preds: dict[str, pd.DataFrame], n_boot: int = 1000, seed: int = 42) -> dict:
    """Bootstrap over studies: spread of each model's macro AUC and of its difference to the first model."""
    rng = np.random.default_rng(seed)
    names = list(preds)
    yv = y[LABELS].to_numpy()
    pv = {k: preds[k][LABELS].to_numpy() for k in names}
    res: dict[str, list[float]] = {k: [] for k in names}
    for _ in range(n_boot):
        idx = rng.integers(0, len(yv), len(yv))
        yb = yv[idx]
        cols = [j for j in range(len(LABELS)) if 0 < yb[:, j].sum() < len(yb)]
        for k in names:
            res[k].append(float(np.mean([roc_auc_score(yb[:, j], pv[k][idx, j]) for j in cols])))
    base = np.array(res[names[0]])
    return {k: {"std": float(np.std(v)), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
                "diff_vs_" + names[0]: float(np.mean(np.array(v) - base)),
                "p_better_than_" + names[0]: float(np.mean(np.array(v) > base))} for k, v in res.items()}
