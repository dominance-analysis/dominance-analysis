# Dominance-Analysis: A Python Library for Accurate and Intuitive Relative Importance of Predictors

[![PyPI version](https://img.shields.io/badge/pypi-2.0.0-blue.svg)](https://pypi.org/project/dominance-analysis/)
[![Downloads](https://static.pepy.tech/badge/dominance-analysis)](https://pepy.tech/project/dominance-analysis)
[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/github/license/dominance-analysis/dominance-analysis.svg)](https://github.com/dominance-analysis/dominance-analysis/blob/master/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/dominance-analysis/dominance-analysis.svg)](https://github.com/dominance-analysis/dominance-analysis/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/dominance-analysis/dominance-analysis.svg)](https://github.com/dominance-analysis/dominance-analysis/network/members)
[![GitHub issues](https://img.shields.io/github/issues/dominance-analysis/dominance-analysis.svg)](https://github.com/dominance-analysis/dominance-analysis/issues)
[![Documentation Status](https://readthedocs.org/projects/dominance-analysis/badge/?version=latest)](https://dominance-analysis.readthedocs.io/en/latest/?badge=latest)
[![OpenSSF Best Practices](https://bestpractices.coreinfrastructure.org/projects/6769/badge)](https://bestpractices.coreinfrastructure.org/projects/6769)

*This package is designed to determine the relative importance of predictors for both regression and classification models. The determination of relative importance depends on how one defines importance; Budescu (1993) and Azen and Budescu (2003) proposed using dominance analysis (DA) because it invokes a general and intuitive definition of "relative importance" that is based on the additional contribution of a predictor in all subset models. The purpose of determining predictor importance in the context of DA is not model selection alone, but rather uncovering the individual contributions of the predictors.*

*When the target is a continuous variable, the package determines the dominance of one predictor over another by comparing their incremental R² contribution across all subset models. When the target variable is categorical/binary, it compares their incremental Pseudo R² contribution across all subset models.*

---

## Table of Contents

- [What's New in v2.0.0](#whats-new-in-v200)
- [Installation](#installation)
- [Important Parameters](#important-parameters)
- [Dominance Analysis — The Significance](#dominance-analysis--the-significance)
- [Dominance Analysis — The Math](#dominance-analysis--the-math)
- [Pseudo R² for Classification / Logistic Regression](#pseudo-r-for-classification--logistic-regression)
- [Dominance Statistics](#dominance-statistics)
- [Dominance Levels](#dominance-levels)
- [User Guide (v2.0.0)](#user-guide-v200)
  - [Continuous Target (Regression)](#continuous-target-regression)
  - [Binary / Multiclass Target (Classification)](#binary--multiclass-target-classification)
  - [Correlation Matrix Input](#correlation-matrix-input)
  - [Covariance Matrix Input](#covariance-matrix-input)
  - [Scikit-learn Integration](#scikit-learn-integration)
  - [SHAP Comparison](#shap-comparison)
  - [Command-Line Interface (CLI)](#command-line-interface-cli)
  - [Interactive Streamlit Dashboard](#interactive-streamlit-dashboard)
- [Legacy v1 Compatibility & Examples](#legacy-v1-compatibility--examples)
- [Documentation](#documentation)
- [Authors & License](#authors--license)
- [References](#references)

---

## What's New in v2.0.0

- **Parallelized core engine (`dominance_analysis.dominance_v2`)** with `n_jobs`, memory-safe worker allocation, OOM prevention, `DominanceConfig`, and a pure-NumPy Newton-Raphson solver for binary logistic regression.
- **Full v1 functional parity** in v2: raw, correlation, and covariance matrices (`DataFormat`), `incremental_rsquare()`, `dominance_level()`, `predict_*_dominance()`, and native **Plotly** visualizations (no `cufflinks` dependency).
- **Scikit-learn integration**: `DominanceSelector`, `DominanceRegressor`, `DominanceClassifier`.
- **SHAP comparison**: `ComparisonWithSHAP` (Pearson/Spearman correlation, top-k agreement, rank differences, Plotly comparison chart).
- **CLI (`dominance`)** for running analyses (`txt`/`csv`/`json`/`html`) and monitoring feature-importance drift.
- **Interactive Streamlit dashboard** for exploring CSV datasets in the browser.
- **Backward compatibility**: The original v1 module remains completely untouched at `dominance_analysis.dominance`.

---

## Installation

Core package (Python 3.9+):

```bash
pip install dominance-analysis
```

Optional feature groups:

```bash
pip install "dominance-analysis[cli]"        # CLI tool (`dominance`)
pip install "dominance-analysis[shap]"       # SHAP comparison utilities
pip install "dominance-analysis[dashboard]"  # Streamlit interactive dashboard
pip install "dominance-analysis[ml]"         # shap + plotly + streamlit + click
pip install "dominance-analysis[all]"        # all extras including jupyter
```

---

## Important Parameters

Most users only need `data`, `target`, `objective`, and optionally `top_k` and `n_jobs=-1`:

| Parameter | Default | Options / Notes |
| :--- | :--- | :--- |
| `data` | *(required)* | Complete dataset as a `pd.DataFrame` (raw rows, correlation matrix, or covariance matrix) |
| `target` | *(required)* | Name of the target column inside `data` |
| `top_k` | `None` | Number of top features to analyze; defaults to `min(n_features, 15)` |
| `objective` | `TaskType.REGRESSION` | `TaskType.REGRESSION` (`1`) or `TaskType.CLASSIFICATION` (`0`) |
| `pseudo_r2` | `PseudoR2Type.MCFADDEN` | `"mcfadden"`, `"nagelkerke"`, `"cox_and_snell"`, `"estrella"` *(classification only)* |
| `data_format` | `DataFormat.RAW` | `DataFormat.RAW` (`0`), `DataFormat.CORRELATION` (`1`), or `DataFormat.COVARIANCE` (`2`) *(matrix modes: regression only)* |
| `n_jobs` | `1` | Parallel worker processes (`-1` = auto-allocate safely within available RAM) |
| `verbose` | `True` | Print progress, speed, ETA, and free RAM during execution |
| `config` | `None` | Optional `DominanceConfig` or `dict` for custom memory, batching, and progress settings |
| `selection_strategy` | `"univariate"` | Pre-selection when `top_k < n_features`: `"univariate"`, `"random_forest"`, `"lasso"`, `"correlation"`, `"auto"` |
| `correlation_threshold` | `0.85` | Threshold used when `selection_strategy="correlation"` |

Legacy v1 raw values (`objective=0/1`, `pseudo_r2="mcfadden"`, `data_format=0/1/2`) are still accepted.

**Note:** Because Dominance Analysis fits all $2^p - 1$ subset models, keeping `top_k <= 15` is recommended for interactive runs. For wider datasets, use `top_k` feature pre-selection (or dimensionality reduction such as PCA / Factor Analysis).

---

## Dominance Analysis — The Significance!

Dominance Analysis, according to Azen and Budescu, meets three important criteria for measuring relative importance:

1. **Error reduction**: The technique is defined in terms of its ability to reduce error in predicting the outcome variable.
2. **Direct comparison**: It permits direct comparison of measures within a model (e.g., $X_1$ is twice as important as $X_2$).
3. **Complete effect decomposition**: It permits inferences concerning an attribute's direct effect (by itself), total effect (with all other attributes), and partial effect (with various combinations of other predictors).

Hence, Dominance Analysis is robust, intuitive, and straightforward to interpret.

---

## Dominance Analysis — The Math!

Dominance Analysis measures relative importance in a pairwise fashion: two predictors are compared in the context of all $2^{(p-2)}$ models that contain subsets of the remaining predictors. For $p$ total predictors, the algorithm builds $2^p - 1$ models (all non-empty subset models) and computes the incremental R² contribution of each predictor when added to every subset of the other predictors.

Consider 4 predictors: $X_1, X_2, X_3, X_4$. There are $2^4 - 1 = 15$ models:
- $\binom{4}{1} = 4$ models with 1 predictor
- $\binom{4}{2} = 6$ models with 2 predictors
- $\binom{4}{3} = 4$ models with 3 predictors
- $\binom{4}{4} = 1$ complete model with all 4 predictors

The additional contributions of $X_1$ are the increases in proportion of variance explained when $X_1$ is added to every subset of the remaining predictors: $\{\cdot\}, \{X_2\}, \{X_3\}, \{X_4\}, \{X_2, X_3\}, \{X_2, X_4\}, \{X_3, X_4\}, \{X_2, X_3, X_4\}$.

Below is the illustration of formulas used to compute the averaged additional contributions within model size for 4 predictors (where <img src="https://raw.githubusercontent.com/dominance-analysis/dominance-analysis/master/images/formula1.JPG" alt="R2_Y.X"> denotes the proportion of variance in $Y$ accounted for by predictors $X$, and <img src="https://raw.githubusercontent.com/dominance-analysis/dominance-analysis/master/images/formula2.JPG" alt="R2_Y.X1X3"> denotes the variance accounted for by $X_1$ and $X_3$):

<img src="https://raw.githubusercontent.com/dominance-analysis/dominance-analysis/master/images/formulas.JPG" alt="Dominance Analysis formulas table">
<p align="center"><em>Table 1</em></p>

For regression, the proportion of variance measure is R². Because standard R² does not apply to logistic regression / classification, **Pseudo R²** measures are used instead.

The beauty of Dominance Analysis is that the sum of the overall average incremental R² across all predictors **equals the R² of the complete model**. Therefore, the total R² can be cleanly attributed across predictors:

<img src="https://raw.githubusercontent.com/dominance-analysis/dominance-analysis/master/images/PercentRel.jpg" alt="Percentage relative importance illustration">
<p align="center"><em>Table 2</em></p>

Percentage Relative Importance is computed by dividing each predictor's overall average incremental R² (Total Dominance) by the complete model R².

---

## Pseudo R² for Classification / Logistic Regression

Measures of fit in logistic regression can be based on maximum likelihood statistics (reviewed in Amemiya 1981; Menard 2000; Mittlböck & Schemper 1996; Zheng & Agresti 2000). Four criteria were used to select R² analogues for logistic regression:

1. **Boundedness**: Varies between $0$ (no fit) and $1$ (perfect fit).
2. **Linear invariance**: Invariant to nonsingular linear transformations.
3. **Monotonicity**: Does not decrease when adding a predictor.
4. **Intuitive interpretability**: Agrees with the scale of linear R² for intermediate values.

Four Pseudo R² measures are implemented:

**1. McFadden's Pseudo R² (default)** — satisfies all four criteria and is computationally simplest:

$$R^2_{\text{McFadden}} = 1 - \frac{\ln(L_{\text{full}})}{\ln(L_{\text{null}})}$$

**2. Nagelkerke Pseudo R²** — rescales Cox & Snell to $[0, 1]$ (satisfies three of four criteria):

$$R^2_{\text{Nagelkerke}} = \frac{1 - \left(\frac{L_{\text{null}}}{L_{\text{full}}}\right)^{2/N}}{1 - L_{\text{null}}^{2/N}}$$

**3. Cox & Snell Pseudo R²** — satisfies three of four criteria:

$$R^2_{\text{Cox and Snell}} = 1 - \left(\frac{L_{\text{null}}}{L_{\text{full}}}\right)^{2/N}$$

**4. Estrella Pseudo R²** — satisfies all four criteria:

$$R^2_{\text{Estrella}} = 1 - \left(\frac{\ell_{\text{full}}}{\ell_{\text{null}}}\right)^{-\frac{2}{N}\,\ell_{\text{null}}}$$

---

## Dominance Statistics

To capture a predictor's direct, total, and partial effects, this library reports four dominance statistics:

1. **Interactional Dominance** — The incremental R² contribution of predictor $X$ when added to the model containing *all other predictors*:
   $R^2_{Y.X_1,X_2,X_3,X_4} - R^2_{Y.X_2,X_3,X_4}$.
2. **Individual Dominance** — The R² of the single-predictor model containing only $X$:
   $R^2_{Y.X_1}$.
3. **Average Partial Dominance** — The average of the predictor's averaged incremental R² contributions across all intermediate subset sizes (excluding individual and complete models).
4. **Total Dominance** — The overall average incremental contribution of the predictor across all model sizes.

<img src="https://raw.githubusercontent.com/dominance-analysis/dominance-analysis/master/images/Dom%20Stat.jpg" alt="Dominance statistics calculation">
<p align="center"><em>Table 3</em></p>

<img src="https://raw.githubusercontent.com/dominance-analysis/dominance-analysis/master/images/Dominance_Analysis.JPG" alt="Dominance analysis example values">
<p align="center"><em>Table 4</em></p>

---

## Dominance Levels

Three hierarchical levels of dominance can hold between any pair of predictors:

- **Complete Dominance**: Predictor $X_i$ completely dominates $X_j$ if its additional R² contribution exceeds $X_j$'s in **every** subset model that excludes both $X_i$ and $X_j$.
- **Conditional Dominance**: Predictor $X_i$ conditionally dominates $X_j$ if its **averaged** additional contribution exceeds $X_j$'s at **every model size**.
- **General Dominance**: Predictor $X_i$ generally dominates $X_j$ if its **overall averaged** additional contribution (Total Dominance) exceeds $X_j$'s.

Complete dominance implies conditional dominance, which implies general dominance. For $p > 3$, the converse does not necessarily hold.

---

## User Guide (v2.0.0)

Runnable notebooks for all examples below are available in [`examples/v2/`](https://github.com/dominance-analysis/dominance-analysis/tree/master/examples/v2).

### Continuous Target (Regression)

```python
from sklearn.datasets import load_diabetes
from dominance_analysis import Dominance, TaskType

df = load_diabetes(as_frame=True).frame
dom = Dominance(data=df, target="target", top_k=8, objective=TaskType.REGRESSION, n_jobs=-1)

print("Complete model R²:", dom.complete_r_squared)
stats = dom.dominance_stats()
print(stats)

# v1-compatible methods
inc_r2 = dom.incremental_rsquare()
levels = dom.dominance_level()

# Native Plotly visualizations (Bar, Pie, Waterfall)
bar_fig, pie_fig, waterfall_fig = dom.plot_incremental_rsquare()
```

### Binary / Multiclass Target (Classification)

```python
from sklearn.datasets import load_breast_cancer
from dominance_analysis import Dominance, TaskType, PseudoR2Type

df = load_breast_cancer(as_frame=True).frame
dom = Dominance(
    data=df,
    target="target",
    top_k=10,
    objective=TaskType.CLASSIFICATION,
    pseudo_r2=PseudoR2Type.MCFADDEN,
    n_jobs=-1,
)

print("Complete model Pseudo R²:", dom.complete_r_squared)
print(dom.dominance_stats())
print(dom.dominance_level())
```

### Correlation Matrix Input

```python
from dominance_analysis import Dominance, TaskType, DataFormat

corr_data = df.corr()
dom_corr = Dominance(
    data=corr_data,
    target="target",
    objective=TaskType.REGRESSION,
    data_format=DataFormat.CORRELATION,
)
print(dom_corr.dominance_stats())
print(dom_corr.dominance_level())
```

### Covariance Matrix Input

```python
from dominance_analysis import Dominance, TaskType, DataFormat

cov_data = df.cov()
dom_cov = Dominance(
    data=cov_data,
    target="target",
    objective=TaskType.REGRESSION,
    data_format=DataFormat.COVARIANCE,
)
print(dom_cov.dominance_stats())
print(dom_cov.dominance_level())
```

### Scikit-learn Integration

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from dominance_analysis.dominance_sklearn import (
    DominanceSelector,
    DominanceRegressor,
    DominanceClassifier,
)

pipe = Pipeline([
    ("selector", DominanceSelector(top_k=5, objective="regression", n_jobs=-1)),
    ("model", Ridge()),
])
pipe.fit(X_train, y_train)
print("Selected features:", pipe.named_steps["selector"].selected_features_)
```

### SHAP Comparison

```python
from sklearn.ensemble import RandomForestRegressor
from dominance_analysis.dominance_comparison import ComparisonWithSHAP

model = RandomForestRegressor(random_state=42).fit(X, y)
comp = ComparisonWithSHAP(model=model, data=X, target=y, top_k=6, objective="regression")
comp.compute_dominance(n_jobs=-1)
comp.compute_shap()
print(comp.compare())
print(comp.summary())
comp.plot_comparison(save_path="dominance_vs_shap.html")
```

### Command-Line Interface (CLI)

```bash
dominance --version
dominance analyze --data data.csv --target y --type regression --top-k 10 --jobs -1 --format txt
dominance analyze --data data.csv --target y --type regression --top-k 10 --format csv --output results.csv
dominance monitor --baseline old_results.csv --current new_results.csv --threshold 5.0
```

### Interactive Streamlit Dashboard

```bash
pip install "dominance-analysis[dashboard]"
streamlit run dominance_analysis/dominance_analysis/streamlit_app.py
```

---

## Legacy v1 Compatibility & Examples

- The original v1 module remains completely untouched at `dominance_analysis.dominance`.
- The original v1 notebooks remain untouched in [`examples/`](https://github.com/dominance-analysis/dominance-analysis/tree/master/examples).
- New v2 self-contained notebooks (using built-in `scikit-learn` datasets) are in [`examples/v2/`](https://github.com/dominance-analysis/dominance-analysis/tree/master/examples/v2).
- See [`docs/Migration-v1-to-v2.rst`](https://github.com/dominance-analysis/dominance-analysis/blob/master/docs/Migration-v1-to-v2.rst) for the full list of v1 → v2 differences.

<details>
<summary><strong>Historical v1 Example Outputs & Screenshots</strong></summary>

Original v1 walkthrough screenshots are preserved in the [`images/`](https://github.com/dominance-analysis/dominance-analysis/tree/master/images) directory:
- Regression (raw, correlation, covariance): `Housing_Data_Dominance.JPG`, `housing_data_dominance_stats_latest.JPG`, `Dominance_Level_Boston.JPG`, `bar_boston_house_price.png`, `pie_boston_house_price.png`, `WaterFall_Boston.png`
- Classification (Breast Cancer): `Breast_Cancer_Data_Dominance_Latest.JPG`, `breast_cancer_data_dominance_stats_latest.JPG`, `Dominance_Levels_Breast_Cancer.JPG`, `bar_breast_cancer_latest.png`, `pie_breast_cancer_latest.png`, `WaterFall_Breast_Cancer.png`

*Note: `Dominance_Datasets.get_boston()` was removed in v2 because `scikit-learn` removed `load_boston` in v1.2.*

</details>

---

## Documentation

- **Read the Docs**: https://dominance-analysis.readthedocs.io/en/latest/
- **GitHub Pages**: https://dominance-analysis.github.io/dominance-analysis/
- **Migration Guide**: [docs/Migration-v1-to-v2.rst](https://github.com/dominance-analysis/dominance-analysis/blob/master/docs/Migration-v1-to-v2.rst)
- **Changelog**: [CHANGELOG.md](https://github.com/dominance-analysis/dominance-analysis/blob/master/CHANGELOG.md)

---

## Authors & License

This package is based on the methodology developed by Budescu, Azen, and Traxel (see references) and is released under the [MIT License](https://github.com/dominance-analysis/dominance-analysis/blob/master/LICENSE).

Developed by [Shashank Shekhar](https://github.com/quintshekhar), [Sajan Bhagat](https://github.com/bhagatsajan0073), [Kunjithapatham Sivakumar](https://github.com/Vibish), and [Bala Koteshwar Kolluri](https://github.com/balakolluri). Pull requests submitted to the [GitHub Repo](https://github.com/dominance-analysis/dominance-analysis) are encouraged!

---

## References

1. Azen, R. (2000). *Inference for predictor comparisons: Dominance analysis and the distribution of R² differences.* Dissertation Abstracts International B, 61/10, 5616.
2. Azen, R., Budescu, D. V., & Reiser, B. (2001). Criticality of predictors in multiple regression. *British Journal of Mathematical and Statistical Psychology*, 54, 201–225.
3. Azen, R., & Budescu, D. V. (2003). The dominance analysis approach for comparing predictors in multiple regression. *Psychological Methods*, 8(2), 129–148. https://doi.org/10.1037/1082-989X.8.2.129
4. Azen, R., & Budescu, D. V. (2006). Comparing predictors in multivariate regression models: An extension of dominance analysis. *Journal of Educational and Behavioral Statistics*, 31(2), 157–180. https://doi.org/10.3102/10769986031002157
5. Azen, R., & Traxel, N. (2009). Using dominance analysis to determine predictor importance in logistic regression. *Journal of Educational and Behavioral Statistics*, 34(3), 319–347. https://doi.org/10.3102/1076998609332754
6. Budescu, D. V. (1993). Dominance analysis: A new approach to the problem of relative importance of predictors in multiple regression. *Psychological Bulletin*, 114(3), 542–551. https://doi.org/10.1037/0033-2909.114.3.542
7. Luo, W., & Azen, R. (2013). Determining predictor importance in hierarchical linear models using dominance analysis. *Journal of Educational and Behavioral Statistics*, 38(1), 3–31. https://doi.org/10.3102/1076998612458319
