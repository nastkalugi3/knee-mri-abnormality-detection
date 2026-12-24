"""Rank blending and the metric."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import knee_blend
from knee_common import LABELS


@pytest.fixture
def leg():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.random((40, 12)), columns=LABELS, index=[f"s{i}" for i in range(40)])


def test_only_the_order_of_a_model_matters(leg):
    order, weights = list(leg.index), knee_blend.flat(a=0.7, b=0.3)
    other = leg.sample(frac=1, random_state=1).set_axis(leg.index)
    plain = knee_blend.rank_blend({"a": leg, "b": other}, weights, order)
    squashed = knee_blend.rank_blend({"a": leg**9 / 50, "b": other}, weights, order)
    pd.testing.assert_frame_equal(plain, squashed)


def test_a_study_missing_in_one_model_uses_the_other_and_one_missing_in_both_gets_a_half(leg):
    weights = knee_blend.flat(a=0.5, b=0.5)
    blend = knee_blend.rank_blend({"a": leg.iloc[:-1], "b": leg.iloc[:-2]}, weights, [*leg.index[:-1], "new"])
    only_a = leg.iloc[:-1][LABELS].rank(pct=True).iloc[-1].to_numpy()
    np.testing.assert_allclose(blend.iloc[-2][LABELS].to_numpy(dtype=float), only_a)
    assert (blend.iloc[-1][LABELS] == 0.5).all()


def test_macro_auc_is_the_mean_over_labels_with_both_classes(leg):
    truth = (leg.sample(frac=1, random_state=2).set_axis(leg.index) > 0.6).astype(int)
    truth["ACL"] = 0
    macro, per_label = knee_blend.macro_auc(truth, leg)
    assert "ACL" not in per_label and len(per_label) == 11
    assert macro == pytest.approx(np.mean([roc_auc_score(truth[c], leg[c]) for c in LABELS if c != "ACL"]))


def test_bootstrap_is_reproducible_and_brackets_the_estimate(leg):
    noise = pd.DataFrame(np.random.default_rng(3).normal(0, 0.3, leg.shape), columns=LABELS, index=leg.index)
    truth = ((leg + noise) > 0.6).astype(int)
    first = knee_blend.bootstrap_macro(truth, {"a": leg}, n_boot=100)
    assert first == knee_blend.bootstrap_macro(truth, {"a": leg}, n_boot=100)
    assert first["a"]["lo"] < knee_blend.macro_auc(truth, leg)[0] < first["a"]["hi"]
