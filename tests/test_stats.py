"""Intervals quoted in the reports."""

import numpy as np
import pytest
from scipy import stats

from knee_stats import auc_interval, paired_difference

NEW, BASE = [0.88, 0.86, 0.88, 0.87, 0.88], [0.87, 0.83, 0.87, 0.86, 0.87]


def test_paired_difference_agrees_with_scipy():
    expected = stats.ttest_rel(NEW, BASE).confidence_interval(0.95)
    result = paired_difference(NEW, BASE, corrected=False)
    assert result.value == pytest.approx(np.mean(NEW) - np.mean(BASE))
    assert (result.low, result.high) == pytest.approx((expected.low, expected.high))


def test_correction_for_shared_training_studies_widens_five_folds_by_half():
    plain, corrected = (paired_difference(NEW, BASE, corrected=flag) for flag in (False, True))
    assert corrected.high - corrected.low == pytest.approx(1.5 * (plain.high - plain.low))


def test_paired_difference_needs_equal_folds():
    with pytest.raises(ValueError, match="every fold"):
        paired_difference([0.9, 0.8], [0.9])


def test_auc_interval_reproduces_the_published_example():
    # worked example of Hanley & McNeil (1982): AUC 0.893, 51 abnormal and 58 normal cases, standard error 0.032
    result = auc_interval(0.893, 51, 58)
    assert (result.high - result.low) / 2 / 1.96 == pytest.approx(0.032, abs=0.001)


def test_auc_interval_covers_the_truth_in_simulated_studies():
    rng, true_auc, hits = np.random.default_rng(42), stats.norm.cdf(1.2 / np.sqrt(2)), 0
    for _ in range(400):
        positive, negative = rng.normal(1.2, 1, 24), rng.normal(0, 1, 34)
        auc = stats.mannwhitneyu(positive, negative).statistic / (24 * 34)
        low, high = auc_interval(auc, 24, 34)[1:]
        hits += low <= true_auc <= high
    assert 0.90 <= hits / 400 <= 0.98


@pytest.mark.parametrize("args", [(1.2, 5, 5), (0.8, 0, 5)])
def test_auc_interval_rejects_impossible_input(args):
    with pytest.raises(ValueError, match="both classes"):
        auc_interval(*args)
