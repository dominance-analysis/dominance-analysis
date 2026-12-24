Installation and User Guide
===========================

Installation
------------

Core package (Python 3.9+):

.. code-block:: bash

   pip install dominance-analysis

With optional feature groups:

.. code-block:: bash

   pip install "dominance-analysis[cli]"        # Command-line tool (`dominance`)
   pip install "dominance-analysis[shap]"       # SHAP comparison utilities
   pip install "dominance-analysis[dashboard]"  # Streamlit interactive dashboard
   pip install "dominance-analysis[ml]"         # All ML extras (shap, plotly, streamlit, click)
   pip install "dominance-analysis[all]"        # Everything including Jupyter

Quick Start (v2)
----------------

.. code-block:: python

   from dominance_analysis import Dominance, TaskType, PseudoR2Type, DataFormat

   # Regression (raw DataFrame)
   dom_reg = Dominance(
       data=df,
       target="price",
       objective=TaskType.REGRESSION,
       n_jobs=-1,
   )
   stats = dom_reg.dominance_stats()
   print(stats)

   # Classification (logistic regression)
   dom_clf = Dominance(
       data=df_clf,
       target="outcome",
       objective=TaskType.CLASSIFICATION,
       pseudo_r2=PseudoR2Type.MCFADDEN,
       n_jobs=-1,
   )
   print(dom_clf.dominance_stats())

   # Correlation matrix (regression only)
   dom_corr = Dominance(
       data=corr_df,
       target="price",
       objective=TaskType.REGRESSION,
       data_format=DataFormat.CORRELATION,
   )
   print(dom_corr.dominance_stats())

*(Legacy v1 raw integers/strings such as ``objective=0``, ``pseudo_r2="mcfadden"``, and ``data_format=1`` are still accepted.)*

Parameters (``Dominance``)
--------------------------

- ``data`` (``pd.DataFrame``)
  Input dataset (raw observations, correlation matrix, or covariance matrix).
- ``target`` (``str``)
  Name of the target column present in ``data``.
- ``top_k`` (``int | None``, default ``None``)
  Number of top predictors to analyze. Defaults to ``min(n_features, 15)``.
- ``objective`` (``TaskType | int``, default ``TaskType.REGRESSION``)
  ``TaskType.REGRESSION`` (``1``) or ``TaskType.CLASSIFICATION`` (``0``).
- ``pseudo_r2`` (``PseudoR2Type | str``, default ``PseudoR2Type.MCFADDEN``)
  Classification pseudo-R² measure: ``"mcfadden"``, ``"nagelkerke"``, ``"cox_and_snell"``, or ``"estrella"``.
- ``data_format`` (``DataFormat | int``, default ``DataFormat.RAW``)
  ``DataFormat.RAW`` (``0``), ``DataFormat.CORRELATION`` (``1``), or ``DataFormat.COVARIANCE`` (``2``). Correlation/covariance formats apply to regression only.
- ``n_jobs`` (``int``, default ``1``)
  Number of parallel worker processes (``-1`` uses available cores safely within memory limits).
- ``verbose`` (``bool``, default ``True``)
  Print progress, speed, ETA, and free RAM during execution.
- ``config`` (``DominanceConfig | dict | None``, default ``None``)
  Optional memory, batching, and progress configuration.
- ``selection_strategy`` (``str``, default ``"univariate"``)
  Feature pre-selection strategy when ``top_k < n_features``: ``"univariate"``, ``"random_forest"``, ``"lasso"``, ``"correlation"``, or ``"auto"``.
- ``correlation_threshold`` (``float``, default ``0.85``)
  Threshold used by the correlation-based selection strategy.

**Note:** Exhaustive dominance analysis fits :math:`2^p - 1` subset models. Keep ``top_k <= 15`` for interactive runs.

Methods on ``Dominance`` (v2)
-----------------------------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Method
     - Description
   * - ``dominance_stats()``
     - Returns a DataFrame with Interactional, Individual, Average Partial, Total Dominance, and Percentage Relative Importance.
   * - ``complete_model_rsquare()``
     - Returns the R² (or pseudo-R²) of the full model using all predictors.
   * - ``model_stats(columns=None)``
     - Fits all :math:`2^p - 1` subset models and returns a mapping of subset keys to R² values.
   * - ``Dominance_correlation(columns=None)``
     - Computes all subset R² values directly from a correlation or covariance matrix.
   * - ``incremental_rsquare()``
     - Computes average incremental R² per predictor (v1-compatible return value and attributes).
   * - ``predict_general_dominance()``
     - Returns general dominance relationships ranked by total dominance.
   * - ``predict_conditional_dominance()``
     - Returns conditional dominance relationships across subset sizes.
   * - ``predict_complete_dominance()``
     - Returns complete dominance relationships across all subset comparisons.
   * - ``dominance_level()``
     - Returns a combined DataFrame of general, conditional, and complete dominance.
   * - ``plot_incremental_rsquare()``
     - Displays native Plotly Bar, Pie, and Waterfall charts and returns ``(bar_fig, pie_fig, waterfall_fig)``.
   * - ``plot_waterfall_relative_importance(df)``
     - Displays and returns a native Plotly Waterfall chart of percentage relative importance.

Additional v2 Modules
---------------------

- **Scikit-learn integration** (``dominance_analysis.dominance_sklearn``):
  ``DominanceSelector``, ``DominanceRegressor``, ``DominanceClassifier``.
- **SHAP comparison** (``dominance_analysis.dominance_comparison``):
  ``ComparisonWithSHAP``.
- **Command-line interface** (``dominance_analysis.dominance_cli``):
  Run ``dominance analyze --data data.csv --target y`` after installing with ``[cli]``.
- **Streamlit dashboard** (``dominance_analysis.streamlit_app``):
  Launch with ``streamlit run -m dominance_analysis.streamlit_app`` or ``streamlit run path/to/streamlit_app.py``.
