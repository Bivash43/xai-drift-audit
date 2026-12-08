# xai-drift-audit

Auditing the stability of XAI methods (SHAP, LIME) under data drift in credit models.

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for Python and dependency management.

```bash
# Install dependencies (runtime + dev group) and the package in editable mode
uv sync

# Verify linting, type checking, and tests
uv run ruff check .
uv run mypy
uv run pytest
```

### Dataset

Place the raw LendingClub dataset CSV at:

```text
data/raw/accepted_2007_to_2018Q4.csv
```

Running `notebooks/01_explore_data.ipynb` (using the `.venv` kernel) filters 2015 and 2016 resolved loans and writes processed Parquet files to `data/processed/ref_2015.parquet` and `data/processed/later_2016.parquet`.

## Project structure

```text
xai-drift-audit/
├── .github/workflows/ci.yml  # GitHub Actions CI (Ruff, mypy, pytest)
├── configs/                  # Experiment YAML configurations (default.yaml)
├── data/
│   ├── raw/                  # Raw datasets (gitignored)
│   └── processed/            # Cleaned Parquet splits (gitignored)
├── experiments/              # Saved experiment outputs (gitignored)
├── notebooks/                # Exploratory notebooks
├── src/xai_drift_audit/
│   ├── data/loader.py        # Data loading and preprocessing
│   ├── drift/psi.py          # Population Stability Index & drift metrics
│   ├── explain/shap_explainer.py # SHAP & LIME explanation wrappers
│   ├── metrics/stability.py  # Explanation stability & consistency metrics
│   └── models/train.py       # Credit model training & evaluation
└── tests/                    # Pytest test suite
```

## Roadmap

- [x] Project skeleton, `uv` environment, and exploratory data analysis (2015 vs. 2016 LendingClub)
- [ ] Reusable data loader and preprocessing pipeline (`data/loader.py`)
- [ ] Baseline credit default model training & MLflow logging (`models/train.py`)
- [ ] Feature drift quantification via PSI (`drift/psi.py`)
- [ ] SHAP and LIME explanation wrappers (`explain/`)
- [ ] Explanation stability metrics across drifted windows (`metrics/stability.py`)
- [ ] End-to-end experiment runner & unit tests
