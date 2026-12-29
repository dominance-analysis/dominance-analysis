# Changelog

## [2.0.0]

### Added
- Parallelized v2 core engine at `dominance_analysis.dominance_v2` (default top-level export).
- `TaskType`, `DataFormat`, `PseudoR2Type` enums (still accepts legacy `int`/`str` inputs).
- `DominanceConfig` dataclass with `load_dotenv`, memory-safe worker allocation, and OOM prevention.
- Pure-NumPy Newton-Raphson solver for binary logistic regression with logit clipping to avoid overflow.
- Feature selection strategies (`univariate`, `random_forest`, `lasso`, `correlation`, `auto`).
- Scikit-learn integration (`dominance_analysis.dominance_sklearn`): `DominanceSelector`, `DominanceRegressor`, `DominanceClassifier`.
- SHAP comparison (`dominance_analysis.dominance_comparison`): `ComparisonWithSHAP`.
- Command-line interface (`dominance_analysis.dominance_cli`) wired to the `dominance` script entry point.
- Interactive Streamlit dashboard (`dominance_analysis.streamlit_app`).
- Modern `pyproject.toml` packaging with optional extras (`cli`, `shap`, `dashboard`, `ml`, `all`, `dev`, `docs`).
- Modern ReadTheDocs config (`.readthedocs.yaml`), `docs/conf.py`, and `docs/Migration-v1-to-v2.rst`.

### Changed
- `plot_incremental_rsquare()` and `plot_waterfall_relative_importance()` now use native Plotly instead of deprecated `cufflinks` / `DataFrame.append`.
- Minimum Python version updated to **3.9+** (tested through 3.12).
- `dominance_analysis.dominance` (v1) kept **completely untouched** for backward compatibility.

### Fixed
- Implemented `DataFormat.CORRELATION` and `DataFormat.COVARIANCE` in v2 `Dominance` and `Dominance_correlation()`.
- Fixed `predict_complete_dominance()` in v2 to exclude failed candidates.
- Fixed `"Completelly Dominating"` typo in `dominance_level()` → `"Completely Dominating"`.
- Initialized `self.llnull = 0.0` unconditionally in v2 `Dominance.__init__`.
- Fixed circular import in `_fit_batch_worker`.

### Removed
- `Dominance_Datasets.get_boston()` is not included in v2 (`sklearn.datasets.load_boston` was removed in scikit-learn 1.2).
- Dropped legacy `dominance_optimized.py` (superseded by `dominance_v2.py`).
