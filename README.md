# CP610 Group Project: Outlier Detection

Starter project for investigating how feature scaling and parameter settings affect
KNN-distance, Local Outlier Factor (LOF), and Isolation Forest on two tabular datasets.

## Group Members
| Name         | Enrollment |
|--------------|------------|
| Jaimin Vashi | 261033420  |
| Manav Modi   | 261033639  |
| Jerry Nguyen | 261033802  |

## Research question

How do feature scaling and parameter settings affect the detection performance and
stability of KNN distance, Local Outlier Factor, and Isolation Forest across the
Wine Quality (Red) and Breast Cancer Wisconsin (Diagnostic) datasets?

## Important research-design notes

- The detectors use only numerical input features. Wine `quality`, breast-cancer
  `diagnosis`, and breast-cancer `id` are excluded from detector inputs.
- The two datasets are genuinely different collections. They are not two splits of
  one dataset.
- Real-world outlier labels are not supplied by these datasets. Do not claim that
  low wine quality or malignant diagnosis automatically means "outlier".
- The controlled benchmark injects artificial anomalies into held-out observations.
  Its labels are known, but its results only measure performance on the chosen
  artificial anomaly types.
- Fit preprocessing on training data only. Do not use the test set to fit scalers,
  choose thresholds, or tune parameters.
- Treat `contamination` as a decision-threshold/expected-outlier-fraction setting;
  for Isolation Forest it does not itself change the underlying anomaly ranking.
- Report negative results and limitations honestly.

## Datasets

The acquisition script downloads the official UCI archives and keeps the source
files under `data/raw/`:

1. Wine Quality (UCI dataset 186): https://archive.ics.uci.edu/dataset/186/wine+quality
2. Breast Cancer Wisconsin (Diagnostic) (UCI dataset 17):
   https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

Run the acquisition script after installing dependencies. It verifies the expected
red-wine row count and diagnostic dataset schema, then writes the access date and
source references to `results/tables/dataset_sources.csv`. Both UCI pages identify
CC BY 4.0 licensing; include the recommended citations and appropriate credit when
sharing/adapting the data, and observe UCI website privacy/cookie terms. The
downloaded files are not included in the starter package.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## Run

```bash
# Download and validate the official source datasets
python -m src.data_loader

# Run the audit and all four experiment families
python -m src.experiments

# Run the focused detector, data, metric, injection, and scaling tests
python -m pytest -q
```

The experiment script writes reproducible audit, score, overlap, metric, stability,
and failure-case tables under `results/tables/`, figures under `results/figures/`,
and run settings/package versions to `results/experiment_configuration.json`. It
uses the same 70/30 split per seed across methods, fits scalers on training data
only, excludes target and identifier columns, and treats higher scores as more
anomalous. The synthetic benchmark injects anomalies into original test-space data
using training-only feature statistics before applying the train-fitted scaler.

Each notebook (`01_exploration.ipynb` through `06_stability_analysis.ipynb`) calls
the corresponding reusable function in `src/`. Run notebooks from the project root
after installing requirements and downloading the datasets. Notebook 06 can create
its required upstream experiment files when they are not already present.

## Project layout

- `data/raw/`: unchanged official source files and the named-column diagnostic CSV
- `data/processed/`: optional derived datasets
- `src/`: reusable Python implementation
- `notebooks/`: guided analysis notebooks
- `results/`: generated tables and plots
- `report/`: IEEE journal LaTeX starter
- `presentation/`: editable PowerPoint starter

## Reproducibility

- Main random seeds: `42`, `123`, `456`
- Default test fraction: `0.30`
- Default injected anomaly fraction: `0.05`
- Default anomaly types: single-feature and multiple-feature perturbations
- Save all experiment configurations and raw outputs. Report Python/library versions,
  runtime, hardware, and any changes from these defaults.

## Suggested group responsibilities

- Member 1: dataset acquisition, data audit, exploratory analysis, preprocessing.
- Member 2: detector implementations, algorithm comparison, parameter sensitivity.
- Member 3: synthetic anomaly benchmark, evaluation metrics, stability and failure cases.
- All members: verify results, write/review the report, and prepare/present the slides.

Replace the member placeholders in the report and slides with actual names and student
IDs. The contribution statement must describe real work completed; do not claim work
that was not performed.

## AI-use disclosure

Complete the AI-use statement in the report and this README before submission.
Name the tools used, what they helped with, and how the group checked the output.
If no generative AI was used, state that explicitly. Verify every citation and result.
