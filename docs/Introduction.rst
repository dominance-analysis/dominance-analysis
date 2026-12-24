Introduction to Dominance Analysis
==================================

Dominance-Analysis is a Python library built for accurately determining the relative importance of interacting predictors in a statistical model. A variable's individual effect as well as its incremental effect in the presence of other variables is accounted for when identifying its proportionate contribution.

The purpose of Dominance Analysis is not model selection alone, but uncovering the relative contributions of predictors for key driver analysis, explainability, and marginal resource allocation models.

Typical questions it helps answer:

- Which marketing touchpoints in a sales journey have the most impact on conversions?
- Which subgroup prevalence differences in complex surveys are most important?
- Which aspects of a service most strongly influence customer retention or recommendations?

What's Included in v2.0.0
-------------------------

- **Fast Parallel Core (``dominance_v2``)**: Parallelized subset model fitting with ``n_jobs``, pure-NumPy Newton-Raphson solver for binary logistic regression, memory-safe worker allocation, and OOM protection.
- **Full Task & Format Support**: Ordinary Least Squares regression, binary and multiclass logistic regression (McFadden, Nagelkerke, Cox & Snell, Estrella pseudo-R²), plus raw tabular data, correlation matrices, and covariance matrices.
- **Complete Dominance Analysis**: General, Conditional, and Complete dominance levels, incremental R², and modern native Plotly visualizations.
- **Scikit-learn Integration**: ``DominanceSelector``, ``DominanceRegressor``, and ``DominanceClassifier`` compatible with pipelines and cross-validation.
- **SHAP Comparison**: Compare dominance rankings with SHAP feature attributions using ``ComparisonWithSHAP``.
- **CLI & Interactive Dashboard**: Run analyses from the terminal (``dominance``) or explore datasets interactively with the Streamlit web app.
- **Backward Compatibility**: The original v1 implementation remains untouched at ``dominance_analysis.dominance``.
