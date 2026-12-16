"""Metrics for the judge and the rule checks (M3; decisions D2, D6).

Failure is the positive class: a missed failure is the costly error, so the headline is failure
recall, then failure precision and balanced accuracy. Accuracy is computed but not headlined.
Every rate gets a 95% percentile-bootstrap CI, and two setups count as different only when the
paired-bootstrap CI of their difference excludes 0. A rate with no cases (recall with no
failures) is NaN, never 0; resamples where a rate is undefined are left out of its CI.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

N_BOOT = 2000
TREATMENTS = {
    "suboptimal_as_success": "suboptimal counted as success",
    "suboptimal_excluded": "suboptimal episodes excluded",
}
RATES = ("failure_recall", "failure_precision", "success_recall", "balanced_accuracy", "accuracy")
OPERATOR_CLASSES = ("successful", "failure", "suboptimal")


def failure_truth(success_class: pd.Series, treatment: str) -> pd.Series:
    """Operator labels -> True for failure, keeping the index. `suboptimal_excluded` drops those rows (D2)."""
    if treatment not in TREATMENTS:
        raise ValueError(f"treatment must be one of {list(TREATMENTS)}")
    labels = success_class.astype(str)
    unknown = set(labels) - set(OPERATOR_CLASSES)
    if unknown:
        raise ValueError(f"unexpected operator labels {sorted(unknown)}")
    if treatment == "suboptimal_excluded":
        labels = labels[labels != "suboptimal"]
    return labels == "failure"


def predicted_failure(verdicts: Sequence) -> np.ndarray:
    """Judge verdicts -> predicted failure. No verdict (refusal, unreadable reply) counts as failure (D6)."""
    v = pd.Series(list(verdicts), dtype=object)
    unknown = set(v.dropna()) - {"success", "failure"}
    if unknown:
        raise ValueError(f"unexpected verdicts {sorted(unknown)}")
    return (v != "success").to_numpy()


def _ratio(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def _confusion(t: np.ndarray, p: np.ndarray):
    """(tp, fp, fn, tn) along the last axis, so one call scores every bootstrap resample."""
    return (t & p).sum(-1), (~t & p).sum(-1), (t & ~p).sum(-1), (~t & ~p).sum(-1)


def _rates(tp, fp, fn, tn) -> dict[str, np.ndarray]:
    recall, success_recall = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    return {
        "failure_recall": recall,
        "failure_precision": _ratio(tp, tp + fp),
        "success_recall": success_recall,
        "balanced_accuracy": (recall + success_recall) / 2,  # NaN unless both classes are present
        "accuracy": _ratio(tp + tn, tp + fp + fn + tn),
    }


def _pair(true_fail, pred_fail) -> tuple[np.ndarray, np.ndarray]:
    t, p = np.asarray(true_fail, dtype=bool), np.asarray(pred_fail, dtype=bool)
    if t.shape != p.shape:
        raise ValueError(f"truth and prediction differ in length: {len(t)} vs {len(p)}")
    return t, p


def _resamples(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _percentile_ci(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def binary_metrics(true_fail, pred_fail) -> dict:
    """The five rates plus n and the confusion counts, failure as the positive class."""
    t, p = _pair(true_fail, pred_fail)
    tp, fp, fn, tn = (int(x) for x in _confusion(t, p))
    return {
        "n": len(t),
        **{k: float(v) for k, v in _rates(tp, fp, fn, tn).items()},
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def bootstrap_ci(
    true_fail, pred_fail, keys: Sequence[str] = RATES, n_boot: int = N_BOOT, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """95% percentile-bootstrap CI per rate, resampling episodes with replacement."""
    t, p = _pair(true_fail, pred_fail)
    if not len(t):
        return {k: (float("nan"), float("nan")) for k in keys}
    i = _resamples(len(t), n_boot, seed)
    rates = _rates(*_confusion(t[i], p[i]))
    return {k: _percentile_ci(rates[k]) for k in keys}


def paired_difference(
    true_fail, pred_a, pred_b, key: str = "failure_recall", n_boot: int = N_BOOT, seed: int = 0
) -> tuple[float, float, float]:
    """(a - b, CI low, CI high) for one rate, both setups scored on the same resampled episodes."""
    t, a = _pair(true_fail, pred_a)
    _, b = _pair(true_fail, pred_b)
    point = binary_metrics(t, a)[key] - binary_metrics(t, b)[key]
    i = _resamples(len(t), n_boot, seed)
    diffs = _rates(*_confusion(t[i], a[i]))[key] - _rates(*_confusion(t[i], b[i]))[key]
    return (float(point), *_percentile_ci(diffs))


def _labels(x) -> np.ndarray:
    return pd.Series(list(x), dtype=object).fillna("").astype(str).to_numpy()


def _kappa(a: np.ndarray, b: np.ndarray, categories) -> np.ndarray:
    po = (a == b).mean(-1)
    pe = sum((a == c).mean(-1) * (b == c).mean(-1) for c in categories)
    return _ratio(po - pe, 1 - pe)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa between two raters on the same items, for any set of labels. NaN if undefined."""
    a, b = _labels(a), _labels(b)
    if a.shape != b.shape:
        raise ValueError(f"raters labeled different numbers of items: {len(a)} vs {len(b)}")
    return float(_kappa(a, b, np.unique(np.concatenate([a, b]))))


def kappa_ci(a: Sequence, b: Sequence, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap CI for Cohen's kappa, resampling items."""
    a, b = _labels(a), _labels(b)
    if a.shape != b.shape:
        raise ValueError(f"raters labeled different numbers of items: {len(a)} vs {len(b)}")
    i = _resamples(len(a), n_boot, seed)
    return _percentile_ci(_kappa(a[i], b[i], np.unique(np.concatenate([a, b]))))
