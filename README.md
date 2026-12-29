# Dominance Analysis

[![PyPI version](https://img.shields.io/badge/pypi-2.0.0-blue.svg)](https://pypi.org/project/dominance-analysis/)
[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://readthedocs.org/projects/dominance-analysis/badge/?version=latest)](https://dominance-analysis.readthedocs.io/en/latest/)

**Dominance Analysis v2.0.0** is a Python package for determining the relative importance of predictors in regression and classification models using game-theoretic dominance analysis (Shapley Value Regression), based on Budescu (1993), Azen & Budescu (2003), and Azen & Traxel (2009).

## What's New in v2.0.0

- **Parallelized core engine (`dominance_analysis.dominance_v2`)** with `n_jobs`, memory-safe batching, OOM protection, and a pure-NumPy Newton-Raphson solver for binary logistic regression.
- **Full v1 functional parity** in v2: raw, correlation, and covariance matrices (`DataFormat`), `incremental_rsquare()`, `dominance_level()`, `predict_*_dominance()`, and native Plotly visualizations (no `cufflinks` dependency).
- **Scikit-learn integration**: `DominanceSelector`, `DominanceRegressor`, `DominanceClassifier`.
- **SHAP comparison**: `ComparisonWithSHAP`.
- **CLI (`dominance`)** and **Streamlit dashboard**.
- **Backward compatibility**: The original v1 module remains completely untouched at `dominance_analysis.dominance`.

## Installation

```bash
# Core package (Python 3.9+)
pip install dominance-analysis

# Optional extras
pip install "dominance-analysis[cli]"        # CLI tool
pip install "dominance-analysis[shap]"       # SHAP comparison
pip install "dominance-analysis[dashboard]"  # Streamlit dashboard
pip install "dominance-analysis[ml]"         # shap + plotly + streamlit + click
pip install "dominance-analysis[all]"        # all extras including jupyter
```

## Quick Start

```python
from dominance_analysis import Dominance, TaskType, PseudoR2Type, DataFormat

# Regression (raw DataFrame)
dom_reg = Dominance(data=df, target="price", objective=TaskType.REGRESSION, n_jobs=-1)
print(dom_reg.dominance_stats())

# Classification (logistic regression)
dom_clf = Dominance(
    data=df_clf,
    target="outcome",
    objective=TaskType.CLASSIFICATION,
    pseudo_r2=PseudoR2Type.MCFADDEN,
    n_jobs=-1,
)
print(dom_clf.dominance_stats())

# Correlation or covariance matrix (regression only)
dom_corr = Dominance(
    data=corr_df,
    target="price",
    objective=TaskType.REGRESSION,
    data_format=DataFormat.CORRELATION,
)
print(dom_corr.dominance_stats())

# Legacy v1 implementation (unchanged)
from dominance_analysis.dominance import Dominance as LegacyDominance
```

## Parameters (`Dominance`)

Most users only need `data`, `target`, `objective`, and optionally `top_k` and `n_jobs=-1`:

| Parameter | Default | Options / Notes |
| :--- | :--- | :--- |
| `data` | *(required)* | `pd.DataFrame` (raw rows, correlation matrix, or covariance matrix) |
| `target` | *(required)* | Name of the target column inside `data` |
| `top_k` | `None` | Number of top features to analyze; defaults to `min(n_features, 15)` |
| `objective` | `TaskType.REGRESSION` | `TaskType.REGRESSION` (`1`) or `TaskType.CLASSIFICATION` (`0`) |
| `pseudo_r2` | `PseudoR2Type.MCFADDEN` | `"mcfadden"`, `"nagelkerke"`, `"cox_and_snell"`, `"estrella"` *(classification only)* |
| `data_format` | `DataFormat.RAW` | `DataFormat.RAW` (`0`), `CORRELATION` (`1`), or `COVARIANCE` (`2`) *(matrix modes: regression only)* |
| `n_jobs` | `1` | Parallel worker processes (`-1` = auto-allocate safely within available RAM) |
| `verbose` | `True` | Print progress, speed, ETA, and free RAM during execution |
| `config` | `None` | Optional `DominanceConfig` or `dict` for custom memory, batching, and progress settings |
| `selection_strategy` | `"univariate"` | Feature pre-selection when `top_k < n_features`: `"univariate"`, `"random_forest"`, `"lasso"`, `"correlation"`, `"auto"` |
| `correlation_threshold` | `0.85` | Threshold used when `selection_strategy="correlation"` |

Legacy v1 raw values (`objective=0/1`, `pseudo_r2="mcfadden"`, `data_format=0/1/2`) are still accepted.

## CLI

```bash
dominance --help
dominance analyze --data data.csv --target y --top-k 10
```

## Documentation

- Read the Docs: https://dominance-analysis.readthedocs.io/en/latest/
- Migration guide: [docs/Migration-v1-to-v2.rst](docs/Migration-v1-to-v2.rst)
- Changelog: [CHANGELOG.md](CHANGELOG.md)

## Authors & License

Released under the [MIT License](LICENSE) by Sajan Kumar Bhagat, Kunjithapatham Sivakumar, Shashank Shekhar, and Bala Koteshwar Kolluri.
