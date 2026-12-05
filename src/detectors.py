"""Common anomaly-scoring interface. Higher scores always mean more anomalous."""
import numpy as np
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest


def _numeric_matrix(X):
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Detector input must be a finite two-dimensional numeric matrix.")
    return values


class KNNDistanceDetector:
    """Mean distance to k nearest training neighbours."""
    def __init__(self, n_neighbors=10):
        self.n_neighbors = n_neighbors
        self.model = None

    def fit(self, X):
        X = _numeric_matrix(X)
        if len(X) <= self.n_neighbors:
            raise ValueError("n_neighbors must be smaller than the training sample size.")
        self.model = NearestNeighbors(n_neighbors=self.n_neighbors)
        self.model.fit(X)
        return self

    def score_samples(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before score_samples.")
        X = _numeric_matrix(X)
        distances, _ = self.model.kneighbors(X)
        return _validated_scores(distances.mean(axis=1), len(X))

class LOFDetector:
    def __init__(self, n_neighbors=20, contamination=0.05):
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors, contamination=contamination, novelty=True
        )

    def fit(self, X):
        X = _numeric_matrix(X)
        if len(X) <= self.model.n_neighbors:
            raise ValueError("n_neighbors must be smaller than the training sample size.")
        self.model.fit(X)
        return self

    def score_samples(self, X):
        # sklearn's score_samples is lower for more abnormal points.
        X = _numeric_matrix(X)
        return _validated_scores(-self.model.score_samples(X), len(X))

class IsolationForestDetector:
    def __init__(self, contamination=0.05, random_state=42, n_estimators=200, max_samples="auto"):
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=n_estimators,
            max_samples=max_samples,
        )

    def fit(self, X):
        self.model.fit(_numeric_matrix(X))
        return self

    def score_samples(self, X):
        # sklearn's score_samples is lower for more abnormal points.
        X = _numeric_matrix(X)
        return _validated_scores(-self.model.score_samples(X), len(X))


def _validated_scores(scores, expected_length):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != expected_length or not np.isfinite(scores).all():
        raise ValueError("Detector must return one finite numeric score per input row.")
    return scores

def build_detector(name, seed=42, **params):
    name = name.lower()
    if name == "knn":
        return KNNDistanceDetector(**params)
    if name == "lof":
        return LOFDetector(**params)
    if name == "isolation_forest":
        return IsolationForestDetector(random_state=seed, **params)
    raise ValueError(f"Unknown detector: {name}")
