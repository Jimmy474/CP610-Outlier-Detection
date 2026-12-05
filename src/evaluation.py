"""Metrics and set-overlap utilities for outlier detection."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
)

def top_fraction_predictions(scores, fraction=0.05):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError("scores must all be finite.")
    n = max(1, int(np.ceil(len(scores) * fraction)))
    indices = np.argsort(scores, kind="stable")[-n:]
    predictions = np.zeros(len(scores), dtype=int)
    predictions[indices] = 1
    return predictions

def binary_metrics(y_true, scores, fraction=0.05):
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(y_true) != len(scores) or len(y_true) == 0:
        raise ValueError("y_true and scores must have the same non-zero length.")
    if not np.isfinite(scores).all():
        raise ValueError("scores must all be finite.")
    y_pred = top_fraction_predictions(scores, fraction)
    result = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "average_precision": average_precision_score(y_true, scores),
    }
    result["roc_auc"] = roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else float("nan")
    return result

def jaccard_indices(scores_a, scores_b, fraction=0.05):
    if len(scores_a) != len(scores_b):
        raise ValueError("Scores must refer to the same observations.")
    a = set(np.flatnonzero(top_fraction_predictions(scores_a, fraction)))
    b = set(np.flatnonzero(top_fraction_predictions(scores_b, fraction)))
    return len(a & b) / len(a | b) if (a | b) else 1.0


def jaccard_sets(set_a, set_b):
    """Jaccard similarity for already matched observation identifiers."""
    set_a, set_b = set(set_a), set(set_b)
    return len(set_a & set_b) / len(set_a | set_b) if set_a or set_b else 1.0


def spearman_correlation(scores_a, scores_b):
    """Return the finite Spearman rank correlation for matched score vectors."""
    scores_a = np.asarray(scores_a, dtype=float).reshape(-1)
    scores_b = np.asarray(scores_b, dtype=float).reshape(-1)
    if len(scores_a) != len(scores_b) or len(scores_a) == 0:
        raise ValueError("Scores must have the same non-zero length.")
    result = spearmanr(scores_a, scores_b).statistic
    return float(result) if np.isfinite(result) else float("nan")
