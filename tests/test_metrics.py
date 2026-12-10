"""Metrics against cases worked out by hand."""

import math

import numpy as np
import pandas as pd
import pytest

from demo_qc.metrics import (
    binary_metrics,
    bootstrap_ci,
    cohen_kappa,
    failure_truth,
    kappa_ci,
    paired_difference,
    predicted_failure,
)

# 10 episodes, failure = 1: TP 3, FN 1, FP 1, TN 5.
TRUTH = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
PRED = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0], bool)


def test_confusion_matrix_by_hand():
    m = binary_metrics(TRUTH, PRED)
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["n"]) == (3, 1, 1, 5, 10)
    assert m["failure_recall"] == pytest.approx(3 / 4)  # 3 of 4 failures caught
    assert m["failure_precision"] == pytest.approx(3 / 4)  # 3 of 4 failure calls right
    assert m["success_recall"] == pytest.approx(5 / 6)
    assert m["balanced_accuracy"] == pytest.approx((3 / 4 + 5 / 6) / 2)  # 0.7917
    assert m["accuracy"] == pytest.approx(8 / 10)


def test_undefined_rates_are_nan_not_zero():
    m = binary_metrics([False, False, False], [False, True, False])  # no failures in the truth
    assert math.isnan(m["failure_recall"]) and math.isnan(m["balanced_accuracy"])
    assert m["failure_precision"] == 0.0 and m["success_recall"] == pytest.approx(2 / 3)
    ci = bootstrap_ci([False, False, False], [False, True, False])
    assert all(math.isnan(x) for x in ci["failure_recall"])


def test_bootstrap_ci_holds_the_estimate_and_is_reproducible():
    t, p = np.tile(TRUTH, 5), np.tile(PRED, 5)  # 50 episodes, same rates
    ci = bootstrap_ci(t, p, seed=7)
    for key, (lo, hi) in ci.items():
        assert lo <= binary_metrics(t, p)[key] <= hi
    assert ci == bootstrap_ci(t, p, seed=7)
    assert bootstrap_ci(t, t)["failure_recall"] == (1.0, 1.0)  # perfect predictions


def test_paired_difference_is_zero_for_identical_setups_and_positive_for_a_better_one():
    t = np.tile(TRUTH, 5)
    assert paired_difference(t, np.tile(PRED, 5), np.tile(PRED, 5)) == (0.0, 0.0, 0.0)
    perfect, blind = t.copy(), np.zeros_like(t)  # catches every failure vs. catches none
    diff, lo, hi = paired_difference(t, perfect, blind)
    assert diff == 1.0 and lo > 0 and hi == 1.0


def test_kappa_by_hand():
    # 50 items; both yes 20, A yes B no 5, A no B yes 10, both no 15:
    # po = 35/50 = 0.70; pe = 0.5*0.6 + 0.5*0.4 = 0.50; kappa = (0.70 - 0.50) / 0.50 = 0.40
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.40)
    lo, hi = kappa_ci(a, b)
    assert lo < 0.40 < hi
    assert cohen_kappa(["failure", "successful", "suboptimal"], ["failure", "successful", "suboptimal"]) == 1.0
    assert math.isnan(cohen_kappa(["failure"] * 4, ["failure"] * 4))  # no variation: undefined
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_treatments_and_non_answers():
    labels = pd.Series(["successful", "failure", "suboptimal"], index=[3, 5, 9])
    assert failure_truth(labels, "suboptimal_as_success").to_dict() == {3: False, 5: True, 9: False}
    assert failure_truth(labels, "suboptimal_excluded").to_dict() == {3: False, 5: True}
    with pytest.raises(ValueError):
        failure_truth(pd.Series(["success"]), "suboptimal_as_success")
    assert predicted_failure(["success", "failure", None]).tolist() == [False, True, True]  # no answer = failure
    with pytest.raises(ValueError):
        predicted_failure(["maybe"])
