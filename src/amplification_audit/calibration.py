"""
calibration.py
===============

Expected Calibration Error (ECE) and reliability-curve utilities used for
checklist item D1 in the technical extension ("Is the engagement
predictor's calibration reported by subgroup, not only in aggregate?").

The binned ECE estimator here partitions predictions into `n_bins`
equal-width bins and takes the count-weighted average of the absolute gap
between mean predicted probability and mean observed outcome within each
bin -- the standard definition used in the calibration literature
(Guo, Pleiss, Sun, & Weinberger, 2017).
"""

from __future__ import annotations

import numpy as np


def reliability_curve(pred: np.ndarray, outcome: np.ndarray, n_bins: int = 10):
    """Compute a binned reliability curve and its expected calibration error.

    Parameters
    ----------
    pred : np.ndarray
        Predicted probabilities in [0, 1].
    outcome : np.ndarray
        Observed binary outcomes (0/1), same length as `pred`.
    n_bins : int
        Number of equal-width bins over [0, 1].

    Returns
    -------
    bin_pred_means : np.ndarray
        Mean predicted probability within each non-empty bin.
    bin_obs_means : np.ndarray
        Mean observed outcome within each non-empty bin.
    ece : float
        Expected calibration error: sum_b (n_b / n) * |pred_b - obs_b|.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(pred, bins) - 1, 0, n_bins - 1)

    bin_pred_means, bin_obs_means, weighted_gaps, counts = [], [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        bp, bo = pred[mask].mean(), outcome[mask].mean()
        bin_pred_means.append(bp)
        bin_obs_means.append(bo)
        weighted_gaps.append(mask.sum() * abs(bp - bo))
        counts.append(mask.sum())

    ece = float(sum(weighted_gaps) / sum(counts))
    return np.array(bin_pred_means), np.array(bin_obs_means), ece


def expected_calibration_error(pred: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> float:
    """Convenience wrapper returning only the scalar ECE."""
    _, _, ece = reliability_curve(pred, outcome, n_bins=n_bins)
    return ece


def subgroup_calibration_report(pred: np.ndarray, outcome: np.ndarray, group: np.ndarray, n_bins: int = 10) -> dict:
    """Run checklist item D1: compute ECE separately for every subgroup label
    found in `group`, plus the pooled aggregate ECE, so a caller can compare
    them directly (the aggregate can look fine while a minority subgroup's
    is far worse -- see the technical extension, Section 6.1).

    Returns
    -------
    dict mapping group label -> {"ece": float, "n": int}, plus an
    "__aggregate__" key for the pooled statistic across all groups.
    """
    report = {"__aggregate__": {"ece": expected_calibration_error(pred, outcome, n_bins), "n": len(pred)}}
    for g in np.unique(group):
        mask = group == g
        report[str(g)] = {"ece": expected_calibration_error(pred[mask], outcome[mask], n_bins), "n": int(mask.sum())}
    return report
