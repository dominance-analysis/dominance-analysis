Migrating from v1 to v2
=======================

Version 2.0.0 keeps the original v1 module **completely untouched** at ``dominance_analysis.dominance`` while making the modernized v2 engine (``dominance_analysis.dominance_v2``) the default top-level import.

What Changed
------------

- **Default import points to v2**:
  ``from dominance_analysis import Dominance`` now imports from ``dominance_analysis.dominance_v2``.
- **Legacy v1 import still works unchanged**:
  ``from dominance_analysis.dominance import Dominance`` still imports the original v1 implementation.
- **Parallel execution & configuration**:
  New optional parameters ``n_jobs``, ``verbose``, ``config`` (``DominanceConfig``), ``selection_strategy``, and ``correlation_threshold``.
- **Enums with raw-value compatibility**:
  ``TaskType``, ``DataFormat``, and ``PseudoR2Type`` are provided alongside support for v1's raw ``int``/``str`` values.
- **Modernized plotting**:
  ``plot_incremental_rsquare()`` and ``plot_waterfall_relative_importance()`` now use native **Plotly** instead of deprecated ``cufflinks`` and ``pandas.DataFrame.append``.
- **Bug fixes in v2**:
  - ``predict_complete_dominance()`` now excludes predictors that fail the complete-dominance check.
  - ``dominance_level()`` spells ``"Completely Dominating"`` correctly (v1 used ``"Completelly Dominating"``).
  - Binary logistic regression clips logits before ``exp()`` to avoid overflow warnings.
- **Removed from v2**:
  ``Dominance_Datasets.get_boston()`` is not included in v2 because ``scikit-learn`` removed ``load_boston`` in v1.2.
- **Python requirement**:
  Python 3.9+ (Python 2.7 / 3.5–3.7 support has been dropped).
- **CLI & extras**:
  Optional dependencies are organized under ``[cli]``, ``[shap]``, ``[dashboard]``, ``[ml]``, and ``[all]``.
