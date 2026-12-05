import numpy as np
import pandas as pd
import pytest

from src.anomaly_generator import inject_anomalies
from src.data_loader import _validate_wine
from src.detectors import build_detector
from src.evaluation import binary_metrics, top_fraction_predictions
from src.preprocessing import scale_train_test


@pytest.mark.parametrize("name", ["knn", "lof", "isolation_forest"])
def test_detectors_return_finite_anomaly_oriented_scores(name):
    rng = np.random.default_rng(42)
    training = rng.normal(size=(80, 4))
    normal_test = np.zeros((1, 4))
    anomalous_test = np.full((1, 4), 12.0)
    detector = build_detector(name, seed=42, **{
        "knn": {"n_neighbors": 5},
        "lof": {"n_neighbors": 10},
        "isolation_forest": {},
    }[name]).fit(training)

    scores = detector.score_samples(np.vstack([normal_test, anomalous_test]))

    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
    assert scores[1] > scores[0]
    if name == "lof":
        assert detector.model.novelty is True


def test_detector_factory_rejects_neighbor_count_not_smaller_than_training_set():
    with pytest.raises(ValueError, match="smaller than the training"):
        build_detector("knn", n_neighbors=5).fit(np.ones((5, 2)))


def test_wine_validation_rejects_mixed_dataset_shape():
    mixed = pd.DataFrame({"feature": np.zeros(6497), "quality": np.ones(6497)})

    with pytest.raises(ValueError, match="1,599 red-wine"):
        _validate_wine(mixed)


def test_wine_validation_accepts_expected_red_only_dimensions():
    red_only = pd.DataFrame({
        **{f"feature_{i}": np.zeros(1599) for i in range(11)},
        "quality": np.ones(1599),
    })

    assert _validate_wine(red_only).shape == (1599, 12)


@pytest.mark.parametrize("mode,expected_features", [("single", 1), ("multiple", 2)])
def test_injection_uses_training_statistics_and_keeps_metadata_aligned(mode, expected_features):
    test = pd.DataFrame(
        np.full((20, 4), 1_000_000.0),
        index=np.arange(100, 120),
        columns=["a", "b", "c", "d"],
    )
    means = np.zeros(4)
    stds = np.ones(4)

    corrupted, labels, metadata = inject_anomalies(
        test, means, stds, fraction=0.25, seed=12, mode=mode, return_metadata=True
    )

    assert labels.sum() == 5
    assert metadata.shape[0] == 5
    assert set(metadata["row_index"]) == set(test.index[labels == 1])
    assert all(len(value.split(",")) == expected_features for value in metadata["changed_features"])
    assert np.isfinite(corrupted.to_numpy()).all()
    for row in metadata.itertuples():
        changed = row.changed_features.split(",")
        unchanged = [column for column in test.columns if column not in changed]
        assert np.isin(corrupted.loc[row.row_index, changed].to_numpy(), [-6.0, 6.0]).all()
        np.testing.assert_array_equal(
            corrupted.loc[row.row_index, unchanged].to_numpy(),
            test.loc[row.row_index, unchanged].to_numpy(),
        )
    np.testing.assert_array_equal(corrupted.to_numpy()[labels == 0], test.to_numpy()[labels == 0])


def test_injection_rejects_missing_training_statistics():
    with pytest.raises(TypeError):
        inject_anomalies(pd.DataFrame([[1.0, 2.0]]))


def test_top_fraction_and_metrics_use_continuous_scores_and_fixed_count():
    scores = np.arange(100, dtype=float)
    predictions = top_fraction_predictions(scores, fraction=0.05)
    metrics = binary_metrics(predictions, scores, fraction=0.05)

    assert predictions.sum() == 5
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["average_precision"] == 1.0


def test_scalers_are_fitted_on_training_partition_only():
    training = pd.DataFrame({"x": [0.0, 2.0], "y": [10.0, 20.0]})
    test = pd.DataFrame({"x": [100.0], "y": [200.0]})

    _train_scaled, test_scaled, scaler = scale_train_test(training, test, "minmax")

    assert scaler.data_max_.tolist() == [2.0, 20.0]
    assert test_scaled.tolist() == [[50.0, 19.0]]