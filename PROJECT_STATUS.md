# Coding and analysis status

The coding and analysis workflow is implemented for the official UCI Wine Quality
(Red) and Breast Cancer Wisconsin (Diagnostic) datasets. Dataset acquisition,
feature validation, exploratory audit, real-data comparison, scaling and parameter
sensitivity, controlled synthetic evaluation, and stability/failure-case analysis
are reproducible with `python -m src.data_loader` followed by
`python -m src.experiments`.

The workflow stores unchanged source files under `data/raw/`, generated numerical
results under `results/tables/`, figures under `results/figures/`, and experiment
configuration/package versions under `results/experiment_configuration.json`.
Tests are run with `python -m pytest -q`.

The IEEE report, presentation, and final submission packaging remain outside the
scope of this coding/analysis workflow. Natural outlier labels are not available in
the source datasets, and synthetic benchmark results apply only to the documented
injection procedure.
