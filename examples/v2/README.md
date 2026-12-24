# Dominance Analysis v2 Examples

Self-contained notebooks showcasing the v2.0.0 API (using built-in `scikit-learn` datasets — no external data files required).

The original v1 notebooks remain untouched in the parent `examples/` directory.

| Notebook | Covers |
| :--- | :--- |
| `01_Regression_Diabetes.ipynb` | OLS regression, `TaskType.REGRESSION`, `dominance_stats()`, `incremental_rsquare()`, `dominance_level()`, native Plotly charts |
| `02_Classification_Breast_Cancer.ipynb` | Binary logistic regression, `PseudoR2Type.MCFADDEN`, `top_k=10` |
| `03_Correlation_and_Covariance_Matrix.ipynb` | `DataFormat.CORRELATION` and `DataFormat.COVARIANCE` (replaces legacy Boston Housing examples) |
| `04_Sklearn_Pipeline_Integration.ipynb` | `DominanceSelector`, `DominanceRegressor`, `DominanceClassifier` |
| `05_SHAP_Comparison.ipynb` | `ComparisonWithSHAP` (requires `pip install "dominance-analysis[shap]"`) |

## Running Locally

```bash
pip install "dominance-analysis[all]"
jupyter notebook examples/v2
```
