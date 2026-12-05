"""Reproducible audits and experiments for the CP610 outlier-detection project."""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
import json
from pathlib import Path
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from src.anomaly_generator import inject_anomalies
from src.config import ANOMALY_FRACTION, RANDOM_SEEDS, SCALING_METHODS, TEST_SIZE
from src.data_loader import PROJECT_ROOT, load_local_datasets, write_source_manifest
from src.detectors import build_detector
from src.evaluation import (
    binary_metrics,
    jaccard_indices,
    jaccard_sets,
    spearman_correlation,
    top_fraction_predictions,
)
from src.preprocessing import scale_train_test

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
RESULT_DIR = PROJECT_ROOT / "results"
DETECTOR_SPECS = {
    "knn": {"n_neighbors": 10},
    "lof": {"n_neighbors": 20, "contamination": ANOMALY_FRACTION},
    "isolation_forest": {"contamination": ANOMALY_FRACTION},
}
METRICS = ["precision", "recall", "f1", "roc_auc", "average_precision"]
OUTPUT_PREFIXES = {
    "wine_quality_red": "wine",
    "breast_cancer_wisconsin": "breast_cancer",
}


def _ensure_output_dirs():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def _dataset_items():
    return load_local_datasets()


def _split(X, seed):
    return train_test_split(X, test_size=TEST_SIZE, random_state=seed, shuffle=True)


def _as_frame(values, index, columns):
    return pd.DataFrame(np.asarray(values), index=index, columns=columns)


def _observation_id(raw, row_index):
    if "id" in raw.columns:
        return raw.loc[row_index, "id"]
    return row_index


def _record_scores(dataset, X, raw, indices, seed, detector, scores, **settings):
    predictions = top_fraction_predictions(scores, ANOMALY_FRACTION)
    rows = []
    for offset, row_index in enumerate(indices):
        row = {
            "dataset": dataset,
            "sample_index": row_index,
            "observation_id": _observation_id(raw, row_index),
            "seed": seed,
            "detector": detector,
            "score": float(scores[offset]),
            "flagged_top_5_percent": int(predictions[offset]),
        }
        row.update(settings)
        rows.append(row)
    return rows


def _save_figure(fig, filename, *aliases):
    _ensure_output_dirs()
    fig.tight_layout()
    for output_name in (filename, *aliases):
        fig.savefig(FIGURE_DIR / output_name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_data_audit():
    """Audit both detector matrices and save tables and exploratory figures."""
    _ensure_output_dirs()
    audit_rows, correlation_rows, finding_rows = [], [], []
    statistic_frames = []
    for dataset, (X, _raw) in _dataset_items().items():
        numeric = X.apply(pd.to_numeric, errors="coerce")
        description = numeric.describe().T
        description["skewness"] = numeric.skew()
        description["range"] = description["max"] - description["min"]
        description["highly_skewed_abs_skew_gt_1"] = description["skewness"].abs() > 1
        description.insert(0, "dataset", dataset)
        description.insert(1, "feature", description.index)
        statistic_frames.append(description.reset_index(drop=True))

        correlations = X.corr()
        for row_offset, feature_a in enumerate(correlations.columns):
            for feature_b in correlations.columns[row_offset + 1:]:
                correlation_rows.append({
                    "dataset": dataset,
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "pearson_correlation": correlations.loc[feature_a, feature_b],
                })

        range_order = description["range"].sort_values(ascending=False)
        skewed = description.loc[description["skewness"].abs() > 1, "feature"].tolist()
        strong_correlations = [
            f"{row['feature_a']}–{row['feature_b']} ({row['pearson_correlation']:.2f})"
            for row in correlation_rows if row["dataset"] == dataset
            and abs(row["pearson_correlation"]) >= 0.8
        ]
        finding_rows.append({
            "dataset": dataset,
            "rows": len(X),
            "features": X.shape[1],
            "missing_values": int(X.isna().sum().sum()),
            "positive_infinities": int(np.isposinf(X.to_numpy(dtype=float)).sum()),
            "negative_infinities": int(np.isneginf(X.to_numpy(dtype=float)).sum()),
            "duplicate_rows_retained": int(X.duplicated().sum()),
            "largest_feature_ranges": "; ".join(
                f"{feature}={range_order[feature]:.4g}" for feature in range_order.index[:3]
            ),
            "features_with_abs_skewness_over_1": "; ".join(skewed),
            "feature_pairs_with_abs_correlation_at_least_0_8": "; ".join(strong_correlations),
            "cleaning_decision": "No rows removed; targets/identifiers excluded, unusual values retained for outlier study.",
        })

        for feature in X.columns:
            series = X[feature]
            counts = series.value_counts(dropna=False, normalize=True)
            finite = np.isfinite(pd.to_numeric(series, errors="coerce").to_numpy(dtype=float))
            audit_rows.append({
                "dataset": dataset,
                "rows": len(X),
                "feature_count": X.shape[1],
                "feature": feature,
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "positive_infinity_count": int(np.isposinf(series.to_numpy(dtype=float)).sum()),
                "negative_infinity_count": int(np.isneginf(series.to_numpy(dtype=float)).sum()),
                "invalid_numeric_count": int((~finite & ~series.isna().to_numpy()).sum()),
                "unique_values": int(series.nunique(dropna=False)),
                "constant": bool(series.nunique(dropna=False) <= 1),
                "near_constant": bool(series.nunique(dropna=False) > 1 and not counts.empty and counts.iloc[0] >= 0.99),
                "duplicate_rows_in_feature_matrix": int(X.duplicated().sum()),
            })

        columns = 3
        rows = int(np.ceil(X.shape[1] / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(15, 3.2 * rows))
        for axis, feature in zip(np.asarray(axes).reshape(-1), X.columns):
            sns.histplot(data=X, x=feature, kde=True, ax=axis)
            axis.set_title(feature)
        for axis in np.asarray(axes).reshape(-1)[len(X.columns):]:
            axis.remove()
        prefix = OUTPUT_PREFIXES[dataset]
        _save_figure(fig, f"{prefix}_histograms.png")

        fig, axes = plt.subplots(rows, columns, figsize=(15, 3.2 * rows))
        for axis, feature in zip(np.asarray(axes).reshape(-1), X.columns):
            sns.boxplot(y=X[feature], ax=axis)
            axis.set_title(feature)
        for axis in np.asarray(axes).reshape(-1)[len(X.columns):]:
            axis.remove()
        _save_figure(fig, f"{prefix}_boxplots.png")

        fig, axis = plt.subplots(figsize=(max(10, X.shape[1] * 0.45), max(8, X.shape[1] * 0.38)))
        sns.heatmap(X.corr(), cmap="coolwarm", center=0, ax=axis)
        axis.set_title(f"Feature correlation: {dataset}")
        _save_figure(fig, f"{prefix}_correlation_heatmap.png")

    audits = pd.DataFrame(audit_rows)
    statistics = pd.concat(statistic_frames, ignore_index=True)
    correlations = pd.DataFrame(correlation_rows)
    findings = pd.DataFrame(finding_rows)
    audits.to_csv(TABLE_DIR / "data_audit.csv", index=False)
    statistics.to_csv(TABLE_DIR / "descriptive_statistics.csv", index=False)
    correlations.to_csv(TABLE_DIR / "feature_correlations.csv", index=False)
    findings.to_csv(TABLE_DIR / "data_audit_findings.csv", index=False)
    for dataset, prefix in (("wine_quality_red", "wine"), ("breast_cancer_wisconsin", "breast_cancer")):
        audits[audits["dataset"] == dataset].to_csv(TABLE_DIR / f"{prefix}_data_audit.csv", index=False)
        statistics[statistics["dataset"] == dataset].to_csv(
            TABLE_DIR / f"{prefix}_descriptive_statistics.csv", index=False
        )
    write_source_manifest()
    print(audits.groupby("dataset")["rows"].first().to_string())
    return audits, statistics, correlations, findings


def _plot_algorithm_comparison(dataset, scores):
    frame = pd.DataFrame(scores)
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(data=frame, x="detector", y="flagged_top_5_percent", hue="seed", ax=axis)
    axis.set_title(f"Top-5% detections across seeds: {dataset}")
    axis.set_ylabel("Flagged test observations")
    _save_figure(fig, f"{OUTPUT_PREFIXES[dataset]}_algorithm_comparison.png")


def _plot_overlap(dataset, overlap):
    columns = ["knn_flagged", "lof_flagged", "isolation_forest_flagged"]
    matrix = overlap.groupby(columns).size().unstack(fill_value=0)
    fig, axis = plt.subplots(figsize=(10, max(4, len(matrix) * 0.45)))
    sns.heatmap(matrix, annot=True, fmt="g", cmap="Blues", ax=axis)
    axis.set_title(f"Detection patterns across algorithms: {dataset}")
    _save_figure(fig, f"{OUTPUT_PREFIXES[dataset]}_algorithm_overlap.png")


def run_real_data_comparison():
    """Compare top-5% anomaly rankings using matched, standard-scaled splits."""
    _ensure_output_dirs()
    score_rows, pair_rows, overlap_rows = [], [], []
    for dataset, (X, raw) in _dataset_items().items():
        for seed in RANDOM_SEEDS:
            X_train, X_test = _split(X, seed)
            X_train_scaled, X_test_scaled, _ = scale_train_test(X_train, X_test, "standard")
            scores = {}
            for name, params in DETECTOR_SPECS.items():
                detector = build_detector(name, seed=seed, **params).fit(X_train_scaled)
                detector_scores = detector.score_samples(X_test_scaled)
                scores[name] = detector_scores
                score_rows.extend(_record_scores(
                    dataset, X, raw, X_test.index, seed, name, detector_scores,
                    scaling="standard", parameters=json.dumps(params, sort_keys=True),
                ))
            predictions = {name: top_fraction_predictions(value) for name, value in scores.items()}
            for left, right in combinations(DETECTOR_SPECS, 2):
                pair_rows.append({
                    "dataset": dataset, "seed": seed, "algorithm_a": left, "algorithm_b": right,
                    "jaccard": jaccard_indices(scores[left], scores[right]),
                })
            for offset, row_index in enumerate(X_test.index):
                flags = {name: int(values[offset]) for name, values in predictions.items()}
                overlap_rows.append({
                    "dataset": dataset,
                    "seed": seed,
                    "sample_index": row_index,
                    "observation_id": _observation_id(raw, row_index),
                    "knn_flagged": flags["knn"],
                    "lof_flagged": flags["lof"],
                    "isolation_forest_flagged": flags["isolation_forest"],
                    "detection_count": sum(flags.values()),
                    "detection_pattern": "+".join(name for name, flag in flags.items() if flag) or "none",
                    **X.loc[row_index].to_dict(),
                    **{f"{name}_score": float(value[offset]) for name, value in scores.items()},
                })

    score_frame = pd.DataFrame(score_rows)
    pair_frame = pd.DataFrame(pair_rows)
    overlap_frame = pd.DataFrame(overlap_rows)
    score_frame.to_csv(TABLE_DIR / "real_data_algorithm_scores.csv", index=False)
    pair_frame.to_csv(TABLE_DIR / "real_data_algorithm_overlap_pairs.csv", index=False)
    overlap_frame.to_csv(TABLE_DIR / "real_data_algorithm_overlap.csv", index=False)
    comparison = (pair_frame.groupby(["dataset", "algorithm_a", "algorithm_b"])["jaccard"]
                  .agg(["mean", "std"]).reset_index())
    comparison.to_csv(TABLE_DIR / "real_data_algorithm_comparison.csv", index=False)
    for dataset in overlap_frame["dataset"].unique():
        _plot_algorithm_comparison(
            dataset,
            [{"detector": name, "seed": seed,
              "flagged_top_5_percent": int(overlap_frame.loc[
                  (overlap_frame["dataset"] == dataset) & (overlap_frame["seed"] == seed),
                  f"{name}_flagged",
              ].sum())}
             for name in DETECTOR_SPECS for seed in RANDOM_SEEDS],
        )
        _plot_overlap(dataset, overlap_frame[overlap_frame["dataset"] == dataset])
    return score_frame, comparison, overlap_frame


def run_scaling_study():
    """Compare rankings and detected sets across train-fitted scaling choices."""
    _ensure_output_dirs()
    score_rows, jaccard_rows, spearman_rows = [], [], []
    for dataset, (X, raw) in _dataset_items().items():
        for seed in RANDOM_SEEDS:
            X_train, X_test = _split(X, seed)
            scores_by_setting = {}
            for scaling in SCALING_METHODS:
                X_train_scaled, X_test_scaled, _ = scale_train_test(X_train, X_test, scaling)
                for name, params in DETECTOR_SPECS.items():
                    detector = build_detector(name, seed=seed, **params).fit(X_train_scaled)
                    scores = detector.score_samples(X_test_scaled)
                    scores_by_setting[(name, scaling)] = scores
                    score_rows.extend(_record_scores(
                        dataset, X, raw, X_test.index, seed, name, scores,
                        scaling=scaling, parameters=json.dumps(params, sort_keys=True),
                    ))
            for name in DETECTOR_SPECS:
                for left, right in combinations(SCALING_METHODS, 2):
                    a, b = scores_by_setting[(name, left)], scores_by_setting[(name, right)]
                    jaccard_rows.append({
                        "dataset": dataset, "seed": seed, "detector": name,
                        "scaling_a": left, "scaling_b": right,
                        "jaccard": jaccard_indices(a, b),
                    })
                    spearman_rows.append({
                        "dataset": dataset, "seed": seed, "detector": name,
                        "scaling_a": left, "scaling_b": right,
                        "spearman": spearman_correlation(a, b),
                    })
    scores = pd.DataFrame(score_rows)
    jaccard = pd.DataFrame(jaccard_rows)
    spearman = pd.DataFrame(spearman_rows)
    scores.to_csv(TABLE_DIR / "scaling_scores.csv", index=False)
    jaccard.to_csv(TABLE_DIR / "scaling_jaccard.csv", index=False)
    spearman.to_csv(TABLE_DIR / "scaling_spearman.csv", index=False)
    comparison = jaccard.merge(
        spearman, on=["dataset", "seed", "detector", "scaling_a", "scaling_b"]
    )
    comparison.to_csv(TABLE_DIR / "scaling_comparison.csv", index=False)

    for measure, frame, column, filename, title in (
        ("Jaccard", jaccard, "jaccard", "scaling_jaccard_heatmaps.png", "Scaling: detection-set Jaccard"),
        ("Spearman", spearman, "spearman", "scaling_rank_correlation.png", "Scaling: score-rank Spearman correlation"),
    ):
        labels = frame["scaling_a"] + " vs " + frame["scaling_b"]
        plot_data = frame.assign(comparison=labels).groupby(["dataset", "detector", "comparison"])[column].mean().reset_index()
        datasets = list(plot_data["dataset"].unique())
        fig, axes = plt.subplots(1, len(datasets), figsize=(8 * len(datasets), 5), squeeze=False)
        for axis, dataset in zip(axes[0], datasets):
            pivot = plot_data[plot_data["dataset"] == dataset].pivot(
                index="detector", columns="comparison", values=column
            )
            sns.heatmap(pivot, annot=True, fmt=".2f", vmin=-1 if measure == "Spearman" else 0,
                        vmax=1, cmap="coolwarm", ax=axis)
            axis.set_title(dataset)
        fig.suptitle(title)
        _save_figure(fig, filename)
    return scores, comparison


def run_parameter_sensitivity():
    """Study one ranking parameter at a time with all other defaults held fixed."""
    _ensure_output_dirs()
    parameter_specs = {
        "knn": ("n_neighbors", [5, 10, 20]),
        "lof": ("n_neighbors", [10, 20, 35]),
        "isolation_forest": ("max_samples", [0.5, 0.75, 1.0]),
    }
    raw_results = {name: [] for name in parameter_specs}
    overlap_rows = []
    for dataset, (X, raw) in _dataset_items().items():
        for seed in RANDOM_SEEDS:
            X_train, X_test = _split(X, seed)
            X_train_scaled, X_test_scaled, _ = scale_train_test(X_train, X_test, "standard")
            for detector_name, (parameter, values) in parameter_specs.items():
                settings = {}
                for value in values:
                    params = {**DETECTOR_SPECS[detector_name], parameter: value}
                    detector = build_detector(detector_name, seed=seed, **params).fit(X_train_scaled)
                    scores = detector.score_samples(X_test_scaled)
                    settings[value] = scores
                    raw_results[detector_name].extend(_record_scores(
                        dataset, X, raw, X_test.index, seed, detector_name, scores,
                        scaling="standard", parameter=parameter, parameter_value=value,
                        parameters=json.dumps(params, sort_keys=True),
                    ))
                for left, right in combinations(values, 2):
                    overlap_rows.append({
                        "dataset": dataset, "seed": seed, "detector": detector_name,
                        "parameter": parameter, "setting_a": left, "setting_b": right,
                        "jaccard": jaccard_indices(settings[left], settings[right]),
                        "spearman": spearman_correlation(settings[left], settings[right]),
                    })
    for name, rows in raw_results.items():
        pd.DataFrame(rows).to_csv(TABLE_DIR / f"{name}_parameter_sensitivity.csv", index=False)
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(TABLE_DIR / "parameter_overlap.csv", index=False)
    for name in parameter_specs:
        frame = overlap[overlap["detector"] == name]
        pivot = frame.groupby(["dataset", "setting_a", "setting_b"])["jaccard"].mean().reset_index()
        pivot["setting_pair"] = pivot["setting_a"].astype(str) + " vs " + pivot["setting_b"].astype(str)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for axis, dataset in zip(axes, pivot["dataset"].unique()):
            values = pivot[pivot["dataset"] == dataset].pivot(
                index="setting_pair", columns="dataset", values="jaccard"
            )
            sns.heatmap(values, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="Blues", ax=axis)
            axis.set_title(dataset)
        fig.suptitle(f"Parameter sensitivity: {name} top-set Jaccard")
        _save_figure(fig, f"{name}_parameter_sensitivity.png")
    fig, axes = plt.subplots(1, len(parameter_specs), figsize=(15, 5))
    for axis, name in zip(axes, parameter_specs):
        values = overlap[overlap["detector"] == name].groupby(
            ["dataset", "setting_a", "setting_b"]
        )["jaccard"].mean().reset_index()
        values["pair"] = values["setting_a"].astype(str) + " vs " + values["setting_b"].astype(str)
        sns.barplot(data=values, x="pair", y="jaccard", hue="dataset", ax=axis)
        axis.tick_params(axis="x", rotation=45)
        axis.set_title(name)
    _save_figure(fig, "parameter_overlap_heatmaps.png")
    return raw_results, overlap


def run_controlled_benchmark():
    """Evaluate controlled anomalies injected in original test-space features."""
    _ensure_output_dirs()
    run_rows, score_rows = [], []
    for dataset, (X, raw) in _dataset_items().items():
        for seed in RANDOM_SEEDS:
            X_train, X_test = _split(X, seed)
            train_means = X_train.mean(axis=0).to_numpy(dtype=float)
            train_stds = X_train.std(axis=0, ddof=0).to_numpy(dtype=float)
            for mode in ("single", "multiple"):
                X_corrupted, y_true, metadata = inject_anomalies(
                    X_test,
                    train_means,
                    train_stds,
                    fraction=ANOMALY_FRACTION,
                    seed=seed,
                    mode=mode,
                    return_metadata=True,
                )
                metadata_by_index = metadata.set_index("row_index")
                changed_features = metadata_by_index["changed_features"].to_dict()
                changed_indices = metadata_by_index["changed_feature_indices"].to_dict()
                changed_values = {
                    row_index: json.dumps({
                        feature: float(X_corrupted.loc[row_index, feature])
                        for feature in feature_names.split(",")
                    }, sort_keys=True)
                    for row_index, feature_names in changed_features.items()
                }
                for scaling in SCALING_METHODS:
                    X_train_scaled, X_eval_scaled, _ = scale_train_test(X_train, X_corrupted, scaling)
                    for detector_name, params in DETECTOR_SPECS.items():
                        detector = build_detector(detector_name, seed=seed, **params).fit(X_train_scaled)
                        scores = detector.score_samples(X_eval_scaled)
                        predictions = top_fraction_predictions(scores, ANOMALY_FRACTION)
                        metrics = binary_metrics(y_true, scores, ANOMALY_FRACTION)
                        run_rows.append({
                            "dataset": dataset, "seed": seed, "scaling": scaling,
                            "anomaly_mode": mode, "anomaly_fraction": ANOMALY_FRACTION,
                            "injection_magnitude_training_std": 6.0,
                            "detector": detector_name,
                            "parameters": json.dumps(params, sort_keys=True),
                            "test_rows": len(X_test), "injected_rows": int(y_true.sum()),
                            **metrics,
                        })
                        for offset, row_index in enumerate(X_test.index):
                            score_rows.append({
                                "dataset": dataset,
                                "sample_index": row_index,
                                "observation_id": _observation_id(raw, row_index),
                                "seed": seed,
                                "scaling": scaling,
                                "anomaly_mode": mode,
                                "detector": detector_name,
                                "injected_anomaly": int(y_true[offset]),
                                "changed_feature_indices": changed_indices.get(row_index, ""),
                                "changed_features": changed_features.get(row_index, ""),
                                "changed_feature_values": changed_values.get(row_index, ""),
                                "score": float(scores[offset]),
                                "flagged_top_5_percent": int(predictions[offset]),
                            })
    runs = pd.DataFrame(run_rows)
    scores = pd.DataFrame(score_rows)
    runs.to_csv(TABLE_DIR / "synthetic_anomaly_run_results.csv", index=False)
    runs.to_csv(TABLE_DIR / "controlled_benchmark_results.csv", index=False)
    scores.to_csv(TABLE_DIR / "synthetic_anomaly_scores.csv", index=False)
    summary = (runs.groupby(["dataset", "scaling", "anomaly_mode", "detector"])[METRICS]
               .agg(["mean", "std"]).reset_index())
    summary.to_csv(TABLE_DIR / "synthetic_anomaly_summary.csv", index=False)
    summary.to_csv(TABLE_DIR / "controlled_benchmark_summary.csv", index=False)

    for dataset in runs["dataset"].unique():
        subset = runs[runs["dataset"] == dataset]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for axis, mode in zip(axes, ("single", "multiple")):
            sns.barplot(data=subset[subset["anomaly_mode"] == mode], x="scaling", y="f1",
                        hue="detector", errorbar="sd", ax=axis)
            axis.set_title(f"{mode.title()}-feature injections")
            axis.set_ylim(0, 1)
        fig.suptitle(f"Synthetic anomaly F1 across scaling methods: {dataset}")
        prefix = OUTPUT_PREFIXES[dataset]
        _save_figure(
            fig,
            f"{prefix}_synthetic_metrics.png",
            f"{dataset}_f1_scaling.png",
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, dataset in zip(axes, runs["dataset"].unique()):
        subset = scores[(scores["dataset"] == dataset) & (scores["anomaly_mode"] == "multiple")]
        for detector_name in DETECTOR_SPECS:
            selected = subset[subset["detector"] == detector_name]
            if selected["injected_anomaly"].nunique() == 2:
                false_positive_rate, true_positive_rate, _ = roc_curve(
                    selected["injected_anomaly"], selected["score"]
                )
                axis.plot(false_positive_rate, true_positive_rate, label=detector_name)
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.set_title(dataset)
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.legend()
    _save_figure(fig, "synthetic_roc_curves.png")

    fig, axis = plt.subplots(figsize=(10, 5))
    average_precision = runs.groupby(["dataset", "anomaly_mode", "detector"])["average_precision"].mean().reset_index()
    sns.barplot(data=average_precision, x="dataset", y="average_precision",
                hue="detector", ax=axis)
    axis.set_title("Average precision on injected anomaly sets")
    _save_figure(fig, "synthetic_average_precision.png")
    return runs, summary, scores


def _ensure_analysis_inputs():
    if not (TABLE_DIR / "real_data_algorithm_scores.csv").exists():
        run_real_data_comparison()
    if not (TABLE_DIR / "synthetic_anomaly_scores.csv").exists():
        run_controlled_benchmark()


def run_reliability_and_failure_analysis():
    """Summarize seed stability and export interpretable disagreements/misses."""
    _ensure_output_dirs()
    _ensure_analysis_inputs()
    real_scores = pd.read_csv(TABLE_DIR / "real_data_algorithm_scores.csv")
    real_overlap = pd.read_csv(TABLE_DIR / "real_data_algorithm_overlap.csv")
    synthetic_scores = pd.read_csv(TABLE_DIR / "synthetic_anomaly_scores.csv")
    stability_rows = []
    failure_rows = []

    for dataset, (X, raw) in _dataset_items().items():
        data = real_scores[real_scores["dataset"] == dataset]
        seed_samples = {
            seed: set(data[data["seed"] == seed]["sample_index"].tolist())
            for seed in RANDOM_SEEDS
        }
        common_samples = set.intersection(*(seed_samples[seed] for seed in RANDOM_SEEDS))
        for detector in DETECTOR_SPECS:
            selected_by_seed = {}
            for seed in RANDOM_SEEDS:
                method = data[(data["detector"] == detector) & (data["seed"] == seed)]
                selected_by_seed[seed] = set(method.loc[
                    method["flagged_top_5_percent"].eq(1) & method["sample_index"].isin(common_samples),
                    "sample_index",
                ])
            for seed_a, seed_b in combinations(RANDOM_SEEDS, 2):
                stability_rows.append({
                    "dataset": dataset, "detector": detector, "seed_a": seed_a, "seed_b": seed_b,
                    "common_test_observations": len(common_samples),
                    "jaccard_on_common_observations": jaccard_sets(
                        selected_by_seed[seed_a], selected_by_seed[seed_b]
                    ),
                })

        latest_overlap = real_overlap[
            (real_overlap["dataset"] == dataset) & (real_overlap["seed"] == RANDOM_SEEDS[0])
        ].copy()
        selected = latest_overlap[latest_overlap["detection_count"].isin([1, 3])].copy()
        selected["case_type"] = np.where(
            selected["detection_count"].eq(3), "detected_by_all_three", "detected_by_only_one"
        )
        prefix = OUTPUT_PREFIXES[dataset]
        selected.to_csv(TABLE_DIR / f"{prefix}_failure_cases.csv", index=False)
        failure_rows.append(selected)

        fig, axis = plt.subplots(figsize=(max(12, X.shape[1] * 0.55), 7))
        selected_ids = selected["sample_index"].head(40).tolist()
        if selected_ids:
            values = X.loc[selected_ids]
            values = (values - X.mean()) / X.std(ddof=0).replace(0, 1)
            sns.heatmap(values.T, cmap="vlag", center=0, ax=axis)
            axis.set_title(f"Standardized feature profiles for consensus/exclusive detections: {dataset}")
            axis.set_xlabel("Selected original row (seed 42 test split)")
        else:
            axis.text(0.5, 0.5, "No consensus or exclusive detections in the selected split", ha="center")
        _save_figure(fig, f"{OUTPUT_PREFIXES[dataset]}_failure_case_analysis.png")

    stability = pd.DataFrame(stability_rows)
    stability.to_csv(TABLE_DIR / "seed_stability.csv", index=False)
    failures = pd.concat(failure_rows, ignore_index=True)
    missed = synthetic_scores[
        synthetic_scores["injected_anomaly"].eq(1) & synthetic_scores["flagged_top_5_percent"].eq(0)
    ].copy()
    feature_lookup = {name: X for name, (X, _raw) in _dataset_items().items()}
    for feature in sorted(set().union(*(set(matrix.columns) for matrix in feature_lookup.values()))):
        missed[feature] = [
            feature_lookup[row.dataset].loc[row.sample_index, feature]
            if row.dataset in feature_lookup and feature in feature_lookup[row.dataset].columns else np.nan
            for row in missed.itertuples()
        ]
    missed.to_csv(TABLE_DIR / "missed_synthetic_anomalies.csv", index=False)
    failure_counts = (missed.groupby(["dataset", "anomaly_mode", "detector"])
                      .size().rename("missed_injected_anomalies").reset_index())
    failure_counts.to_csv(TABLE_DIR / "synthetic_failure_summary.csv", index=False)

    fig, axis = plt.subplots(figsize=(10, 5))
    stability_summary = stability.groupby(["dataset", "detector"])["jaccard_on_common_observations"].mean().reset_index()
    sns.barplot(data=stability_summary, x="detector", y="jaccard_on_common_observations",
                hue="dataset", ax=axis)
    axis.set_ylim(0, 1)
    axis.set_title("Top-5% detection stability on shared test observations")
    _save_figure(fig, "seed_stability_comparison.png")
    return stability, failures, missed


def save_experiment_configuration():
    """Persist package versions, date, sources, and the shared run settings."""
    packages = {}
    for package in (
        "numpy", "pandas", "scikit-learn", "matplotlib", "seaborn", "scipy",
        "ucimlrepo", "jupyter", "nbformat", "pytest",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    configuration = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "packages": packages,
        "seeds": RANDOM_SEEDS,
        "test_size": TEST_SIZE,
        "anomaly_fraction": ANOMALY_FRACTION,
        "scaling_methods": SCALING_METHODS,
        "detector_defaults": DETECTOR_SPECS,
        "anomaly_injection": {
            "magnitude_training_standard_deviations": 6.0,
            "single_feature": "one randomly selected feature per injected row",
            "multiple_feature": "max(2, feature_count // 4) randomly selected features per injected row",
            "direction": "independent random sign; centered on training mean",
        },
    }
    _ensure_output_dirs()
    (RESULT_DIR / "experiment_configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
    )
    return configuration


def run_all_experiments():
    """Regenerate every coding/analysis output from verified local source files."""
    run_data_audit()
    run_real_data_comparison()
    run_scaling_study()
    run_parameter_sensitivity()
    run_controlled_benchmark()
    run_reliability_and_failure_analysis()
    save_experiment_configuration()
    print("Finished. Generated tables and figures under results/.")


if __name__ == "__main__":
    run_all_experiments()
