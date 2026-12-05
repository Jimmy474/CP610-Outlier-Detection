# Remaining Coding and Analysis Tasks — CP610 Outlier Detection

This checklist is based on the actual contents of `CP610-Outlier-Detection-Starter.zip`.

It deliberately lists **only work that is still missing, incomplete, or must be verified**. The ZIP already contains starter implementations of the detectors, data loader, preprocessing helpers, anomaly generator, evaluation metrics, six notebooks, an experiment runner, result folders, and project configuration. Do not recreate those files from scratch.

This document covers coding and analysis only. The report and presentation are excluded.

---

## 0. Open and verify the starter project

- [x] Extract `CP610-Outlier-Detection-Starter.zip`.
- [x] Open the `CP610-Outlier-Detection` folder in your IDE.
- [x] Create and activate a Python virtual environment.
- [x] Install the packages from `requirements.txt`.
- [x] Run an import check for pandas, NumPy, scikit-learn, Matplotlib, Seaborn, SciPy, and `ucimlrepo`.
- [x] Keep the original ZIP unchanged as a backup.

Commands:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

pip install -r requirements.txt
python -c "import pandas, numpy, sklearn, matplotlib, seaborn, scipy, ucimlrepo; print('Imports OK')"
```

---

## 1. Download and verify the two datasets

**Existing files:** `src/data_loader.py`, `data/raw/`, `data/processed/`.

- [ ] Run `python -m src.data_loader`.
- [ ] Confirm that both CSV files are created in `data/raw/`.
- [ ] Inspect the actual column names, data types, first rows, and dimensions of both files.
- [ ] Confirm that the Wine file contains **red wine records only**. The current downloader attempts to filter a `color` or `type` column if one is present; verify that this actually happened. If the downloaded data contains red and white records without a color column, obtain/filter the red-wine file correctly and update the loader.
- [ ] Confirm that Wine Quality has approximately 1,599 rows and 11 numerical detector features after excluding `quality`.
- [ ] Confirm that Breast Cancer Wisconsin (Diagnostic) has approximately 569 rows and 30 numerical detector features after excluding `id` and `diagnosis`.
- [ ] Check whether the UCI downloader returns the target columns separately and whether joining features and targets creates duplicate or unexpected column names.
- [ ] Record the source URL, download/access date, dataset version or release information, and any data access/use conditions.
- [ ] Keep the original downloaded CSV files unchanged in `data/raw/`.

Expected detector inputs:

| Dataset | Exclude from detector input | Expected numerical input features |
|---|---|---:|
| Wine Quality (Red) | `quality` and any non-feature colour/type field | 11 |
| Breast Cancer Wisconsin (Diagnostic) | `id`, `diagnosis` | 30 |

Do not proceed until the two datasets are confirmed to be the intended datasets.

---

## 2. Complete dataset audit and exploratory analysis

**Existing files:** `src/preprocessing.py`, `notebooks/01_exploration.ipynb`.

The notebook currently contains only a short starter cell. Expand it to perform and save the following analysis for **each dataset**.

- [ ] Build the detector feature matrix, excluding target/identifier columns.
- [ ] Check dimensions and feature names.
- [ ] Check data types and convert only appropriate columns to numeric.
- [ ] Count missing values per feature.
- [ ] Count duplicate rows.
- [ ] Check positive/negative infinity and invalid numeric values.
- [ ] Check constant or near-constant features.
- [ ] Calculate descriptive statistics: count, mean, standard deviation, minimum, quartiles, and maximum.
- [ ] Plot histograms for numerical features.
- [ ] Plot boxplots for numerical features.
- [ ] Plot a feature correlation heatmap.
- [ ] Identify features with very different ranges and highly skewed distributions.
- [ ] Decide whether any cleaning is needed and document the reason. Do not remove observations just because a boxplot marks them as unusual; those may be the observations being studied.
- [ ] Save audit and descriptive-statistics tables as CSV files in `results/tables/`.
- [ ] Save plots in `results/figures/`.

Suggested outputs:

```text
results/tables/
    wine_data_audit.csv
    breast_cancer_data_audit.csv
    wine_descriptive_statistics.csv
    breast_cancer_descriptive_statistics.csv

results/figures/
    wine_histograms.png
    wine_boxplots.png
    wine_correlation_heatmap.png
    breast_cancer_histograms.png
    breast_cancer_boxplots.png
    breast_cancer_correlation_heatmap.png
```

**Analysis to write down for later:** Which features have the largest ranges? Which distributions are skewed? Are there strongly correlated features? What data-quality issues, if any, need treatment?

---

## 3. Verify and finish the existing detector implementations

**Existing file:** `src/detectors.py`.

The three detector classes are already present. Do not rewrite them unless testing reveals a problem.

- [ ] Test `KNNDistanceDetector` on a small sample.
- [ ] Test `LOFDetector` with `novelty=True`.
- [ ] Test `IsolationForestDetector`.
- [ ] Confirm each detector has `fit(X)` and `score_samples(X)` methods.
- [ ] Confirm all methods return one finite numeric score per input row.
- [ ] Confirm that **higher scores always mean more anomalous**. KNN already uses neighbour distance; LOF and Isolation Forest negate scikit-learn's score.
- [ ] Confirm that test observations are scored against the fitted training data.
- [ ] Check that the selected neighbour counts are smaller than the training sample size.
- [ ] Test the common `build_detector()` factory for all three detector names.
- [ ] Add small unit/smoke tests or a notebook cell that checks these behaviours.

Use a small development dataset only for testing the code. Do not use that development dataset as one of the two project datasets.

---

## 4. Finish the experiment pipeline

**Existing files:** `src/experiments.py`, `src/config.py`, `src/preprocessing.py`, `src/evaluation.py`.

The current `src/experiments.py` runs only a basic synthetic-anomaly benchmark. It does **not** yet implement the full real-data comparison, scaling stability, or parameter sensitivity studies below.

First, make sure every experiment uses:

- The same train/test split for all algorithms within a given dataset and seed.
- A 70% training / 30% test split.
- The same selected test observations for all algorithms being compared.
- Scalers fitted on training data only.
- A consistent score direction: higher means more anomalous.
- A consistent top-5% rule when comparing the number/identity of flagged observations.
- Saved raw scores, predictions, configuration values, and random seeds.

Do not use real dataset target labels (`quality` or `diagnosis`) as outlier ground truth.

### 4A. Experiment 1 — Real-data algorithm comparison

**Purpose:** Compare which observations the three algorithms flag on the original datasets. There are no verified natural-outlier labels in these datasets, so this is a comparison of rankings, overlap, and stability—not a precision/recall evaluation.

- [ ] Run KNN distance, LOF, and Isolation Forest on Wine Quality.
- [ ] Run all three on Breast Cancer Wisconsin.
- [ ] Use StandardScaler for this initial comparison.
- [ ] Use the same training/test split for all methods within each seed.
- [ ] Use three seeds: `42`, `123`, and `456`.
- [ ] Rank test observations by anomaly score.
- [ ] Flag the top 5% for a comparable detection set.
- [ ] Save each test observation's score and flag for each algorithm.
- [ ] Calculate pairwise Jaccard similarity between the three flagged sets.
- [ ] Identify observations detected by all three methods and observations detected by only one method.
- [ ] Summarize how the results change across seeds.
- [ ] Create comparison tables and readable plots for both datasets.

Suggested outputs:

```text
results/tables/
    real_data_algorithm_scores.csv
    real_data_algorithm_comparison.csv
    real_data_algorithm_overlap.csv

results/figures/
    wine_algorithm_comparison.png
    breast_cancer_algorithm_comparison.png
    wine_algorithm_overlap.png
    breast_cancer_algorithm_overlap.png
```

### 4B. Experiment 2 — Feature scaling

**Purpose:** Test whether scaling changes anomaly rankings and detected observations.

- [ ] Run each algorithm with no scaling.
- [ ] Run each algorithm with StandardScaler.
- [ ] Run each algorithm with MinMaxScaler.
- [ ] Perform the experiment on both datasets.
- [ ] Repeat with the three random seeds.
- [ ] Keep the train/test splits identical across scaling conditions for a given seed.
- [ ] Fit each scaler on training data only.
- [ ] Use the same top-5% rule for each detection set.
- [ ] Calculate pairwise Jaccard similarity between detected sets for each scaling pair.
- [ ] Calculate Spearman rank correlation between anomaly scores/rankings for each scaling pair.
- [ ] Summarize results by dataset and algorithm.
- [ ] Create comparison charts and heatmaps.

Suggested outputs:

```text
results/tables/
    scaling_scores.csv
    scaling_comparison.csv
    scaling_jaccard.csv
    scaling_spearman.csv

results/figures/
    wine_scaling_comparison.png
    breast_cancer_scaling_comparison.png
    scaling_jaccard_heatmaps.png
    scaling_rank_correlation.png
```

### 4C. Experiment 3 — Parameter sensitivity

**Purpose:** Find out whether reasonable parameter changes alter anomaly rankings and detected observations.

Use StandardScaler for the main parameter study and change one parameter at a time.

- [ ] KNN: test `n_neighbors = 5, 10, 20`.
- [ ] LOF: test `n_neighbors = 10, 20, 35`.
- [ ] Isolation Forest: test `max_samples = 0.5, 0.75, 1.0`.
- [ ] Keep other parameters fixed while changing the parameter under study.
- [ ] Run on both datasets.
- [ ] Repeat with the three seeds.
- [ ] Use the same top-5% rule to form detection sets.
- [ ] Calculate pairwise Jaccard similarity between parameter settings.
- [ ] Compare anomaly score rankings using Spearman correlation where appropriate.
- [ ] Record how many observations are flagged and which observations change.
- [ ] Create parameter sensitivity plots/heatmaps.

Suggested outputs:

```text
results/tables/
    knn_parameter_sensitivity.csv
    lof_parameter_sensitivity.csv
    isolation_forest_parameter_sensitivity.csv
    parameter_overlap.csv

results/figures/
    knn_parameter_sensitivity.png
    lof_parameter_sensitivity.png
    isolation_forest_parameter_sensitivity.png
    parameter_overlap_heatmaps.png
```

**Important:** Isolation Forest's `contamination` primarily sets the decision threshold; it does not provide a useful test of changes in the underlying anomaly-score ranking. Use `max_samples` for the main Isolation Forest parameter-sensitivity experiment. If you also test contamination, analyze how the number of observations classified as outliers changes, not as a change in ranking quality.

---

## 5. Correct and complete the synthetic anomaly generator

**Existing file:** `src/anomaly_generator.py`.

The current `inject_anomalies()` function calculates means and standard deviations from the data passed to it. The current experiment runner passes the already-scaled test set, so the anomaly generator uses test-set statistics. Change this before using it for final experiments.

- [ ] Change the generator so it receives the **training-set feature means and standard deviations** (or equivalent training-derived parameters).
- [ ] Generate anomalies in the original test feature space using only training-derived statistics.
- [ ] After generating anomalies, transform the corrupted test set using the scaler fitted on the original training set.
- [ ] Keep the injected anomaly labels aligned with the correct test rows.
- [ ] Ensure the same corrupted test observations are scored by all three algorithms for a given dataset, seed, scaling condition, and anomaly type.
- [ ] Implement both single-feature and multiple-feature anomaly modes.
- [ ] Record the selected row indices and changed feature indices so the experiment can be inspected and reproduced.
- [ ] Test that the requested anomaly fraction is generated and that labels contain the expected number of positive cases.
- [ ] Document the injection magnitude and construction rule. Do not imply that artificial anomalies represent all natural anomalies.

Correct order for the controlled benchmark:

1. Split the original data into training and test sets.
2. Calculate feature statistics from training data only.
3. Generate artificial anomalies in a copy of the original test data using those training statistics.
4. Fit the selected scaler on original training data only.
5. Transform training data and the corrupted test data using that fitted scaler.
6. Fit each detector on the transformed original training data.
7. Score the transformed corrupted test data.
8. Compare scores with the known injected labels.

---

## 6. Complete Experiment 4 — Synthetic anomaly evaluation

**Existing files:** `src/anomaly_generator.py`, `src/evaluation.py`, `src/experiments.py`, `notebooks/05_synthetic_anomalies.ipynb`.

- [ ] Run the controlled benchmark on Wine Quality.
- [ ] Run it on Breast Cancer Wisconsin.
- [ ] Evaluate single-feature injected anomalies.
- [ ] Evaluate multiple-feature injected anomalies.
- [ ] Use a 5% injected anomaly fraction for the main experiment.
- [ ] Use all three detectors.
- [ ] Compare no scaling, StandardScaler, and MinMaxScaler if feasible; at minimum, report the planned scaling comparison consistently.
- [ ] Use the same generated corrupted test data across algorithms in each matched condition.
- [ ] Calculate precision, recall, F1-score, ROC-AUC, and Average Precision.
- [ ] Use top-5% score ranking for binary precision/recall/F1 predictions.
- [ ] Use continuous anomaly scores for ROC-AUC and Average Precision.
- [ ] Repeat with seeds `42`, `123`, and `456`.
- [ ] Calculate mean and standard deviation for each metric.
- [ ] Save per-run results as well as grouped summaries.
- [ ] Generate metric comparison plots for each dataset and anomaly type.

Suggested outputs:

```text
results/tables/
    synthetic_anomaly_run_results.csv
    synthetic_anomaly_summary.csv

results/figures/
    wine_synthetic_metrics.png
    breast_cancer_synthetic_metrics.png
    synthetic_roc_curves.png
    synthetic_average_precision.png
```

Interpret these results carefully: they measure performance on the specific artificial anomalies created by your procedure. They do not prove that an algorithm detects all naturally occurring outliers.

---

## 7. Complete reliability and failure-case analysis

**Existing files:** `src/evaluation.py`, `notebooks/06_stability_analysis.ipynb`.

### Reliability/stability

- [ ] Compare detection sets across the three random seeds.
- [ ] Calculate pairwise Jaccard similarity across seeds for each dataset and algorithm.
- [ ] Summarize synthetic-benchmark metrics using mean and standard deviation.
- [ ] Identify methods whose results change substantially across seeds.
- [ ] Keep random seeds as repeated runs, not as separate datasets.

### Failure cases and diagnostics

Perform at least one failure-case analysis on **each** original dataset.

- [ ] Find observations detected by all three algorithms.
- [ ] Find observations detected by only one algorithm.
- [ ] Inspect their original feature values and feature distributions.
- [ ] For the synthetic benchmark, list injected anomalies that were missed.
- [ ] Inspect which features were modified in missed cases.
- [ ] Compare single-feature and multiple-feature anomaly failures.
- [ ] Save the selected observations, scores, labels, and explanations in CSV files.
- [ ] Create at least one diagnostic figure for each dataset.

Suggested outputs:

```text
results/tables/
    wine_failure_cases.csv
    breast_cancer_failure_cases.csv
    missed_synthetic_anomalies.csv
    seed_stability.csv

results/figures/
    wine_failure_case_analysis.png
    breast_cancer_failure_case_analysis.png
    seed_stability_comparison.png
```

Do not call a naturally occurring observation a confirmed false positive or false negative: the original datasets do not provide verified natural-outlier labels.

---

## 8. Finish and verify the existing notebooks

The ZIP already includes these six notebooks, but they are starter notebooks and must be expanded to contain the full work above.

- [ ] `01_exploration.ipynb`: complete the data audit, descriptive statistics, and exploratory plots.
- [ ] `02_algorithm_comparison.ipynb`: complete real-data algorithm comparisons and overlap analysis.
- [ ] `03_feature_scaling.ipynb`: complete the three scaling conditions, Jaccard comparisons, and Spearman correlations.
- [ ] `04_parameter_sensitivity.ipynb`: complete all selected parameter settings and comparisons.
- [ ] `05_synthetic_anomalies.ipynb`: use the corrected training-statistics-based anomaly generator and complete metric evaluation.
- [ ] `06_stability_analysis.ipynb`: complete seed stability and failure-case analysis.
- [ ] Make sure notebooks run from top to bottom in a clean environment.
- [ ] Avoid relying on variables created only in another notebook or an earlier interactive session.
- [ ] Make notebooks call reusable functions from `src/` instead of duplicating large amounts of code.

---

## 9. Final coding and result validation

Before considering the coding/analysis work complete:

- [ ] Run the complete workflow from a fresh environment.
- [ ] Confirm both datasets are loaded from the documented source files.
- [ ] Confirm target/identifier columns are excluded from detector inputs.
- [ ] Confirm scalers are fitted on training data only.
- [ ] Confirm all algorithms use matched splits and matched test observations.
- [ ] Confirm anomaly scores have the same direction.
- [ ] Confirm no NaN or infinite anomaly scores are produced.
- [ ] Confirm synthetic anomaly labels match the rows that were modified.
- [ ] Confirm metric calculations use the correct labels and scores.
- [ ] Confirm all three seeds are represented in the saved results.
- [ ] Confirm every table and figure can be regenerated from code.
- [ ] Save the Python package versions and experiment configuration.
- [ ] Save raw per-run results, not only averaged summaries.
- [ ] Check that CSVs and plots are written to the expected `results/` folders.
- [ ] Record any experiment that could not be completed and why.

The final coding/analysis folders should contain actual generated results, not only `.gitkeep` placeholders.

---

## 10. Suggested order of execution

Follow this order to avoid building later experiments on unverified code:

1. Verify installation and dataset downloads.
2. Complete dataset audit and exploratory analysis.
3. Test the three existing detector classes.
4. Complete the common real-data experiment runner.
5. Run Experiment 1: algorithm comparison.
6. Run Experiment 2: feature scaling.
7. Run Experiment 3: parameter sensitivity.
8. Correct the synthetic anomaly generator to use training statistics.
9. Run Experiment 4: synthetic anomaly evaluation.
10. Complete seed stability and failure-case analysis.
11. Expand and run all six notebooks from top to bottom.
12. Re-run the full workflow and verify all saved outputs.

## Completion condition

The coding and analysis phase is complete when both datasets have verified audit outputs, all three detectors have been compared, scaling and parameter sensitivity studies have been run, the controlled synthetic-anomaly evaluation has been completed, reliability and failure cases have been analyzed for both datasets, and all numerical tables/figures can be regenerated from the supplied code.

**Not included in this checklist:** writing the IEEE report, preparing the presentation slides, and packaging the final course submission.
