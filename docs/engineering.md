# Engineering notes

## System boundary

This repository is a retrospective classification pipeline for the 2015 Nepal earthquake survey. It is not an early-warning system, structural-safety certification tool, or causal demographic model.

## Reproducibility contract

- Input data stays local because the authorised survey files are not redistributable.
- All model transformations are inside a scikit-learn pipeline to prevent train/test leakage.
- Every run uses explicit random seeds and writes machine-readable metrics to `reports/model_metrics.json`.
- Data validation fails fast on missing files, duplicate building IDs, invalid targets, or empty joins.

## Development workflow

1. Run `uv sync --dev`.
2. Run `uv run pytest -q` before changing pipeline code.
3. Run `uv run python -m nepal_earthquake.cli --data-dir data --district-id 4` with authorised data.
4. Review the JSON metrics and notebook findings together; do not overwrite the source data.
5. Open a pull request and rely on CI for linting and tests.

## Responsible use

The model is an analytical baseline. It should not be used to allocate aid, deny assistance, or infer that demographic attributes cause structural damage. Geographic identifiers are predictive proxies and require careful governance, calibration, external validation, and stakeholder review before any operational use.
