"""Create labelled artificial anomalies for a controlled benchmark."""
import numpy as np
import pandas as pd

def inject_anomalies(
    X,
    train_means,
    train_stds,
    fraction=0.05,
    seed=42,
    mode="single",
    magnitude=6.0,
    return_metadata=False,
):
    """
    Perturb held-out rows using statistics calculated from the training set.

    Return a copy of X with selected rows perturbed, plus binary labels. When
    ``return_metadata`` is true, also return row and changed-feature metadata.
    1 = injected anomaly; 0 = original observation.
    The anomaly construction is experimental and does not represent every
    possible real-world anomaly.
    """
    if mode not in {"single", "multiple"}:
        raise ValueError("mode must be 'single' or 'multiple'")
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1.")
    if magnitude <= 0:
        raise ValueError("magnitude must be positive.")

    rng = np.random.default_rng(seed)
    arr = np.asarray(X, dtype=float).copy()
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or not np.isfinite(arr).all():
        raise ValueError("X must be a finite two-dimensional feature matrix.")
    n_rows, n_features = arr.shape
    means = np.asarray(train_means, dtype=float).reshape(-1)
    stds = np.asarray(train_stds, dtype=float).reshape(-1)
    if len(means) != n_features or len(stds) != n_features:
        raise ValueError("Training means and standard deviations must match X's features.")
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or (stds < 0).any():
        raise ValueError("Training statistics must be finite and standard deviations non-negative.")
    n_anomalies = int(round(n_rows * fraction))
    if fraction > 0:
        n_anomalies = max(1, n_anomalies)
    selected = rng.choice(n_rows, size=n_anomalies, replace=False)
    labels = np.zeros(n_rows, dtype=int)
    safe_stds = stds.copy()
    safe_stds[safe_stds == 0] = 1.0
    columns = list(X.columns) if isinstance(X, pd.DataFrame) else list(range(n_features))
    metadata = []

    for row in selected:
        if mode == "single":
            cols = [int(rng.integers(0, n_features))]
        else:
            count = min(max(2, n_features // 4), n_features)
            cols = np.asarray(rng.choice(n_features, size=count, replace=False), dtype=int)
        signs = rng.choice([-1.0, 1.0], size=len(cols))
        arr[row, cols] = means[cols] + signs * magnitude * safe_stds[cols]
        labels[row] = 1
        if isinstance(X, pd.DataFrame):
            row_index = X.index[row]
        else:
            row_index = row
        metadata.append({
            "row_index": row_index,
            "row_position": int(row),
            "changed_feature_indices": ",".join(str(int(column)) for column in cols),
            "changed_features": ",".join(str(columns[int(column)]) for column in cols),
        })

    corrupted = pd.DataFrame(arr, index=getattr(X, "index", None), columns=getattr(X, "columns", None))
    if return_metadata:
        return corrupted, labels, pd.DataFrame(metadata)
    return corrupted, labels
