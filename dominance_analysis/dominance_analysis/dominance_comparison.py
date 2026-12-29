"""
Compare Dominance Analysis with SHAP Values
============================================

This module provides tools for comparing dominance analysis results with
SHAP (SHapley Additive exPlanations) importance values to validate findings
and gain deeper insights into feature importance.

Classes
-------
ComparisonWithSHAP : Compare dominance vs SHAP importance
    Compute correlation, ranking agreement, visualization

Example
-------
    >>> import pandas as pd
    >>> from sklearn.datasets import load_breast_cancer
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from dominance_comparison import ComparisonWithSHAP
    >>>
    >>> # Load data
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> X = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])
    >>>
    >>> # Train model
    >>> model = RandomForestClassifier(random_state=42)
    >>> model.fit(X, y)
    >>>
    >>> # Compare methods
    >>> comparison = ComparisonWithSHAP(model=model, data=X, target=y)
    >>> comparison.compute_dominance()
    >>> comparison.compute_shap()
    >>> results = comparison.compare()
    >>> comparison.plot_comparison(save_path='comparison.html')
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

try:
    from .dominance_v2 import Dominance, TaskType
except ImportError:
    warnings.warn("dominance_v2 not found. Install with: pip install dominance-analysis>=2.0.0")

try:
    import shap  # noqa: F401
except ImportError:
    warnings.warn("shap not found. Install with: pip install shap")

try:
    import plotly.express as px  # noqa: F401
    import plotly.graph_objects as go  # noqa: F401
except ImportError:
    warnings.warn("plotly not found for visualizations. Install with: pip install plotly")


class ComparisonWithSHAP:
    """
    Compare dominance analysis with SHAP importance values.

    Computes dominance importance, SHAP importance, and produces
    comprehensive comparison metrics and visualizations.

    Parameters
    ----------
    model : estimator
        Scikit-learn compatible model (must be fitted)
    data : pd.DataFrame
        Feature data used to train model
    target : array-like
        Target variable (optional, required for some comparisons)
    top_k : int, default=15
        Number of top features to display
    objective : str, default='classification'
        Task type ('classification' or 'regression')

    Attributes
    ----------
    dominance_importance_ : pd.Series
        Dominance importance scores (normalized 0-1)
    shap_importance_ : pd.Series
        SHAP importance scores (normalized 0-1)
    comparison_df_ : pd.DataFrame
        Combined comparison DataFrame with metrics

    Examples
    --------
    >>> from dominance_comparison import ComparisonWithSHAP
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.datasets import load_iris
    >>>
    >>> X, y = load_iris(return_X_y=True)
    >>> X = pd.DataFrame(X, columns=[f'f{i}' for i in range(4)])
    >>> model = RandomForestClassifier().fit(X, y)
    >>>
    >>> comp = ComparisonWithSHAP(model=model, data=X, target=y)
    >>> comp.compute_dominance()
    >>> comp.compute_shap()
    >>> results = comp.compare()
    >>> print(results)
    """

    def __init__(
        self,
        model: Any,
        data: pd.DataFrame,
        target: np.ndarray | None = None,
        top_k: int = 15,
        objective: str = 'classification'
    ):
        self.model = model
        self.data = data.copy()
        self.target = target
        self.top_k = top_k
        self.objective = objective
        self.feature_names = data.columns.tolist()

        self.dominance_importance_ = None
        self.shap_importance_ = None
        self.comparison_df_ = None
        self._shap_explainer = None

    def compute_dominance(self, n_jobs: int = -1, verbose: bool = False) -> pd.Series:
        """
        Compute dominance analysis importance.

        Parameters
        ----------
        n_jobs : int, default=-1
            Number of parallel jobs
        verbose : bool, default=False
            Print progress

        Returns
        -------
        importance : pd.Series
            Normalized dominance importance scores (0-1)
        """
        if self.target is None:
            raise ValueError("target is required for dominance analysis")

        # Prepare data
        data_with_target = self.data.copy()
        data_with_target['__target__'] = self.target

        # Determine objective
        objective_map = {
            'regression': TaskType.REGRESSION,
            'classification': TaskType.CLASSIFICATION,
        }
        task_type = objective_map.get(self.objective.lower(), TaskType.CLASSIFICATION)

        # Run dominance analysis (respect top_k cap to avoid combinatorial blowup)
        dom = Dominance(
            data=data_with_target,
            target='__target__',
            objective=task_type,
            top_k=min(self.top_k, len(self.feature_names)),
            n_jobs=n_jobs,
            verbose=verbose
        )

        # Get stats (v2 puts feature names in stats.index and total score in 'Total Dominance')
        stats = dom.dominance_stats()

        # Normalize to 0-1
        score_col = 'Total Dominance' if 'Total Dominance' in stats.columns else stats.columns[0]
        importance_dict = {str(feat): float(val) for feat, val in stats[score_col].items()}

        # Convert to series and normalize
        importance = pd.Series(importance_dict, dtype=float)
        importance = importance / importance.max() if importance.max() > 0 else importance

        self.dominance_importance_ = importance
        return importance

    def compute_shap(self, explainer_type: str = 'auto') -> pd.Series:
        """
        Compute SHAP importance.

        Parameters
        ----------
        explainer_type : str, default='auto'
            Type of SHAP explainer:
            - 'auto': Automatically select based on model type
            - 'tree': TreeExplainer (for tree-based models)
            - 'kernel': KernelExplainer (for any model)
            - 'linear': LinearExplainer (for linear models)

        Returns
        -------
        importance : pd.Series
            Normalized SHAP importance scores (0-1)

        Notes
        -----
        SHAP value computation can be slow for large datasets.
        Consider using a sample of data for initial analysis.
        """
        try:
            import shap
        except ImportError:
            raise ImportError("shap is required. Install with: pip install shap")

        # Select explainer type
        if explainer_type == 'auto':
            explainer_type = self._select_explainer_type()

        try:
            if explainer_type == 'tree':
                # TreeExplainer for tree-based models
                self._shap_explainer = shap.TreeExplainer(self.model)
            elif explainer_type == 'linear':
                # LinearExplainer for linear models
                self._shap_explainer = shap.LinearExplainer(
                    self.model,
                    shap.sample(self.data, min(100, len(self.data)))
                )
            else:
                # KernelExplainer as fallback
                self._shap_explainer = shap.KernelExplainer(
                    self.model.predict_proba if hasattr(self.model, 'predict_proba') else self.model.predict,
                    shap.sample(self.data, min(100, len(self.data)))
                )

            # Compute SHAP values
            shap_values = self._shap_explainer.shap_values(self.data)

            # Handle multi-class / binary 3D SHAP outputs across SHAP versions
            if isinstance(shap_values, list):
                shap_values = np.mean([np.abs(arr) for arr in shap_values], axis=0)
            else:
                shap_arr = np.abs(np.asarray(shap_values))
                if shap_arr.ndim == 3:
                    shap_values = np.mean(shap_arr, axis=2)
                else:
                    shap_values = shap_arr

            # Compute mean importance per feature
            importance_dict = {
                feature: float(np.mean(shap_values[:, i]))
                for i, feature in enumerate(self.feature_names)
            }

            # Convert to series and normalize
            importance = pd.Series(importance_dict, dtype=float)
            importance = importance / importance.max() if importance.max() > 0 else importance

            self.shap_importance_ = importance
            return importance

        except Exception as e:
            raise RuntimeError(f"SHAP computation failed: {e}")

    def _select_explainer_type(self) -> str:
        """Automatically select appropriate SHAP explainer type."""
        model_type = type(self.model).__name__.lower()

        tree_models = ['randomforest', 'gradient', 'xgb', 'lgbm', 'cat', 'extra']
        linear_models = ['linear', 'logistic', 'ridge', 'lasso']

        if any(tree_keyword in model_type for tree_keyword in tree_models):
            return 'tree'
        elif any(linear_keyword in model_type for linear_keyword in linear_models):
            return 'linear'
        else:
            return 'kernel'

    def compare(self) -> pd.DataFrame:
        """
        Compare dominance and SHAP importance.

        Returns
        -------
        comparison_df : pd.DataFrame
            Comparison with columns:
            - Feature: Feature name
            - Dominance: Dominance importance (normalized)
            - SHAP: SHAP importance (normalized)
            - Dominance_Rank: Rank by dominance
            - SHAP_Rank: Rank by SHAP
            - Rank_Diff: Absolute rank difference
            - Correlation: Feature correlation

        Raises
        ------
        RuntimeError
            If dominance or SHAP importance not computed
        """
        if self.dominance_importance_ is None:
            raise RuntimeError("Run compute_dominance() first")
        if self.shap_importance_ is None:
            raise RuntimeError("Run compute_shap() first")

        # Create comparison dataframe
        comparison_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Dominance': [self.dominance_importance_.get(f, 0.0) for f in self.feature_names],
            'SHAP': [self.shap_importance_.get(f, 0.0) for f in self.feature_names],
        })

        # Compute ranks
        comparison_df['Dominance_Rank'] = comparison_df['Dominance'].rank(ascending=False, method='min')
        comparison_df['SHAP_Rank'] = comparison_df['SHAP'].rank(ascending=False, method='min')
        comparison_df['Rank_Diff'] = np.abs(comparison_df['Dominance_Rank'] - comparison_df['SHAP_Rank'])

        # Compute metrics
        comparison_df['Pearson_Corr'] = self._compute_correlation(comparison_df, method='pearson')
        comparison_df['Spearman_Corr'] = self._compute_correlation(comparison_df, method='spearman')

        # Top-K agreement (bounded by actual feature count)
        k_eff = min(self.top_k, len(comparison_df))
        top_k_dominance = set(comparison_df.nlargest(k_eff, 'Dominance')['Feature'])
        top_k_shap = set(comparison_df.nlargest(k_eff, 'SHAP')['Feature'])
        agreement = len(top_k_dominance & top_k_shap) / k_eff if k_eff > 0 else 0.0

        comparison_df['Top_K_Agreement'] = agreement

        # Sort by Dominance
        comparison_df = comparison_df.sort_values('Dominance', ascending=False).reset_index(drop=True)

        self.comparison_df_ = comparison_df
        return comparison_df

    def _compute_correlation(self, df: pd.DataFrame, method: str = 'pearson') -> float:
        """Compute correlation between importance methods."""
        if method == 'pearson':
            corr = df['Dominance'].corr(df['SHAP'], method='pearson')
        else:  # spearman
            corr = df['Dominance_Rank'].corr(df['SHAP_Rank'], method='spearman')
        return corr

    def get_metrics(self) -> dict[str, float]:
        """
        Get comparison metrics.

        Returns
        -------
        metrics : dict
            Dictionary with metrics:
            - pearson_correlation: Pearson correlation
            - spearman_correlation: Spearman rank correlation
            - top_k_agreement: Agreement in top-K features
            - mean_rank_diff: Mean rank difference
        """
        if self.comparison_df_ is None:
            raise RuntimeError("Run compare() first")

        return {
            'pearson_correlation': self.comparison_df_['Dominance'].corr(
                self.comparison_df_['SHAP'],
                method='pearson'
            ),
            'spearman_correlation': self.comparison_df_['Dominance_Rank'].corr(
                self.comparison_df_['SHAP_Rank'],
                method='spearman'
            ),
            'top_k_agreement': self.comparison_df_['Top_K_Agreement'].iloc[0],
            'mean_rank_diff': self.comparison_df_['Rank_Diff'].mean(),
            'max_rank_diff': self.comparison_df_['Rank_Diff'].max(),
        }

    def plot_comparison(
        self,
        top_k: int | None = None,
        save_path: str | None = None
    ) -> Any:
        """
        Create interactive comparison visualization.

        Parameters
        ----------
        top_k : int, optional
            Number of top features to display (default: self.top_k)
        save_path : str, optional
            Path to save HTML file

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Interactive figure

        Example
        -------
        >>> comp.plot_comparison(top_k=10, save_path='comparison.html')
        """
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            raise ImportError("plotly is required for visualization. Install with: pip install plotly")

        if self.comparison_df_ is None:
            raise RuntimeError("Run compare() first")

        if top_k is None:
            top_k = self.top_k

        # Get top features
        top_df = self.comparison_df_.head(top_k).copy()

        # Create subplots
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{'type': 'bar'}, {'type': 'scatter'}]],
            subplot_titles=('Feature Importance Comparison', 'Dominance vs SHAP')
        )

        # Bar chart
        fig.add_trace(
            go.Bar(
                y=top_df['Feature'],
                x=top_df['Dominance'],
                name='Dominance',
                orientation='h',
                marker_color='rgba(31, 119, 180, 0.8)'
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Bar(
                y=top_df['Feature'],
                x=top_df['SHAP'],
                name='SHAP',
                orientation='h',
                marker_color='rgba(255, 127, 14, 0.8)'
            ),
            row=1, col=1
        )

        # Scatter plot
        fig.add_trace(
            go.Scatter(
                x=self.comparison_df_['Dominance'],
                y=self.comparison_df_['SHAP'],
                mode='markers+text',
                text=self.comparison_df_['Feature'],
                textposition='top center',
                marker={"size": 8, "color": self.comparison_df_['Rank_Diff'], "colorscale": 'Viridis'},
                name='Features'
            ),
            row=1, col=2
        )

        # Add diagonal line
        max_val = max(self.comparison_df_['Dominance'].max(), self.comparison_df_['SHAP'].max())
        fig.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode='lines',
                name='Perfect Agreement',
                line={"dash": 'dash', "color": 'gray'}
            ),
            row=1, col=2
        )

        # Update axes
        fig.update_xaxes(title_text='Importance Score', row=1, col=1)
        fig.update_yaxes(title_text='Feature', row=1, col=1)
        fig.update_xaxes(title_text='Dominance Importance', row=1, col=2)
        fig.update_yaxes(title_text='SHAP Importance', row=1, col=2)

        fig.update_layout(
            height=500,
            width=1200,
            title_text=f'Dominance vs SHAP Comparison (Top {top_k} Features)',
            hovermode='closest'
        )

        if save_path:
            fig.write_html(save_path)
            print(f"Comparison plot saved to: {save_path}")

        return fig

    def to_dataframe(self) -> pd.DataFrame:
        """
        Get comparison results as DataFrame.

        Returns
        -------
        df : pd.DataFrame
            Comparison dataframe with all metrics
        """
        if self.comparison_df_ is None:
            raise RuntimeError("Run compare() first")
        return self.comparison_df_.copy()

    def summary(self) -> str:
        """
        Get text summary of comparison.

        Returns
        -------
        summary : str
            Formatted summary text
        """
        if self.comparison_df_ is None:
            raise RuntimeError("Run compare() first")

        metrics = self.get_metrics()

        summary = f"""
Dominance vs SHAP Comparison Summary
====================================

Metrics:
  . Pearson Correlation: {metrics['pearson_correlation']:.4f}
  . Spearman Correlation: {metrics['spearman_correlation']:.4f}
  . Top-K Agreement: {metrics['top_k_agreement']:.2%}
  . Mean Rank Difference: {metrics['mean_rank_diff']:.2f}
  . Max Rank Difference: {metrics['max_rank_diff']:.0f}

Top 5 Features by Dominance:
{self.comparison_df_[['Feature', 'Dominance', 'SHAP', 'Rank_Diff']].head(5).to_string(index=False)}

Interpretation:
  . High correlation indicates agreement between methods
  . High top-K agreement suggests consistent top features
  . Large rank differences indicate disagreement on specific features
"""
        return summary
