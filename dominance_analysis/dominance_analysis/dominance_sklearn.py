"""
Scikit-learn Integration for Dominance Analysis
================================================

This module provides scikit-learn compatible classes for dominance analysis:
- DominanceSelector: Feature selector for sklearn pipelines
- DominanceRegressor: Regression wrapper with feature selection
- DominanceClassifier: Classification wrapper with feature selection

All classes follow sklearn conventions (BaseEstimator, TransformerMixin, etc.)
and integrate seamlessly with sklearn pipelines, GridSearchCV, cross-validation.

Example:
    >>> from dominance_sklearn import DominanceSelector, DominanceRegressor
    >>> from sklearn.pipeline import Pipeline
    >>> from sklearn.ensemble import RandomForestClassifier
    >>>
    >>> # Feature selection pipeline
    >>> pipeline = Pipeline([
    ...     ('selector', DominanceSelector(top_k=5)),
    ...     ('clf', RandomForestClassifier())
    ... ])
    >>> pipeline.fit(X_train, y_train)
    >>> score = pipeline.score(X_test, y_test)
"""
from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

try:
    from .dominance_v2 import Dominance, TaskType
except ImportError as e:
    raise ImportError(
        "dominance_v2 module not found. Error: " + str(e)
    ) from e


class DominanceObjective(str, Enum):
    """Dominance analysis objective type."""
    REGRESSION = "regression"
    CLASSIFICATION = "classification"


class DominanceSelector(BaseEstimator, TransformerMixin):
    """
    Feature selector using dominance analysis.

    Selects the top K features based on dominance analysis importance scores.
    Integrates with sklearn pipelines for automated feature selection.

    Parameters
    ----------
    top_k : int, default=10
        Number of top features to select
    objective : str, default='regression'
        Analysis objective ('regression' or 'classification')
    pseudo_r2 : str, default='nagelkerke'
        Pseudo R² measure for classification
    n_jobs : int, default=-1
        Number of parallel jobs (-1 = use all cores)
    verbose : int, default=0
        Verbosity level

    Attributes
    ----------
    selected_features_ : list
        Names of selected features
    importances_ : pd.DataFrame
        Dominance importance scores for all features
    n_features_in_ : int
        Number of features in input

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.datasets import load_iris
    >>> from dominance_sklearn import DominanceSelector
    >>>
    >>> X, y = load_iris(return_X_y=True)
    >>> X = pd.DataFrame(X, columns=['f1', 'f2', 'f3', 'f4'])
    >>>
    >>> selector = DominanceSelector(top_k=2)
    >>> X_selected = selector.fit_transform(X, y)
    >>> print(selector.selected_features_)  # Selected feature names
    """

    def __init__(
        self,
        top_k: int = 10,
        objective: str = "regression",
        pseudo_r2: str = "nagelkerke",
        n_jobs: int = -1,
        verbose: int = 0,
        config: dict | Any | None = None
    ):
        self.top_k = top_k
        self.objective = objective
        self.pseudo_r2 = pseudo_r2
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.config = config

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> DominanceSelector:
        """
        Fit the selector by computing dominance analysis.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Target variable

        Returns
        -------
        self : DominanceSelector
            Fitted selector instance
        """
        # Preserve DataFrame column names before sklearn converts X to ndarray
        original_columns = X.columns.tolist() if isinstance(X, pd.DataFrame) else None

        # Validate input
        X_arr, y_arr = check_X_y(X, y, accept_sparse=False, multi_output=False)
        self.n_features_in_ = X_arr.shape[1]

        # Build DataFrame with preserved or generated feature names
        feature_names = original_columns or [f"feature_{i}" for i in range(X_arr.shape[1])]
        X = pd.DataFrame(X_arr, columns=feature_names)
        y = y_arr

        # Prepare data
        data = X.copy()
        data['__target__'] = y

        # Map objective string to TaskType
        objective_map = {
            'regression': TaskType.REGRESSION,
            'classification': TaskType.CLASSIFICATION,
            'regressor': TaskType.REGRESSION,
            'classifier': TaskType.CLASSIFICATION,
        }
        task_type = objective_map.get(self.objective.lower(), TaskType.REGRESSION)

        # Run dominance analysis
        try:
            dom = Dominance(
                data=data,
                target='__target__',
                objective=task_type,
                pseudo_r2=self.pseudo_r2,
                top_k=min(self.top_k, X.shape[1]),
                n_jobs=self.n_jobs,
                verbose=self.verbose > 0,
                config=self.config
            )

            # Get feature importance
            stats = dom.dominance_stats()
            self.importances_ = stats.copy()

            # Extract selected features (feature names are in the index)
            self.selected_features_ = stats.index.tolist()[:self.top_k]

            # Store the column indices for efficient transform
            self.selected_indices_ = [feature_names.index(f) for f in self.selected_features_]

        except Exception as e:
            raise RuntimeError(f"Dominance analysis failed: {e}")

        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """
        Select top features.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Features to transform

        Returns
        -------
        X_selected : ndarray, shape (n_samples, len(selected_features_))
            Selected features only
        """
        check_is_fitted(self, ['selected_features_', 'selected_indices_', 'n_features_in_'])
        X = check_array(X, accept_sparse=False)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )

        return X[:, self.selected_indices_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """
        Get output feature names (sklearn >= 0.24).

        Parameters
        ----------
        input_features : array-like of str, optional
            Input feature names

        Returns
        -------
        feature_names_out : ndarray
            Names of selected output features
        """
        check_is_fitted(self, 'selected_features_')
        return np.array(self.selected_features_, dtype=object)


class DominanceRegressor(BaseEstimator, RegressorMixin):
    """
    Regression with dominance-based feature selection.

    Combines DominanceSelector with a downstream regressor for
    automated feature selection and regression in one estimator.

    Parameters
    ----------
    base_estimator : estimator object
        Scikit-learn compatible regressor
    top_k : int, default=10
        Number of top features to select
    n_jobs : int, default=-1
        Number of parallel jobs
    verbose : int, default=0
        Verbosity level

    Attributes
    ----------
    selector_ : DominanceSelector
        Fitted feature selector
    regressor_ : estimator
        Fitted base regressor

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> from dominance_sklearn import DominanceRegressor
    >>>
    >>> reg = DominanceRegressor(
    ...     base_estimator=RandomForestRegressor(),
    ...     top_k=5
    ... )
    >>> reg.fit(X_train, y_train)
    >>> predictions = reg.predict(X_test)
    >>> score = reg.score(X_test, y_test)
    """

    def __init__(self, base_estimator=None, top_k: int = 10, n_jobs: int = -1, verbose: int = 0, config: dict | Any | None = None):
        self.base_estimator = base_estimator
        self.top_k = top_k
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.config = config

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> DominanceRegressor:
        """
        Fit selector and regressor.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Target variable

        Returns
        -------
        self : DominanceRegressor
            Fitted regressor instance
        """
        from sklearn.ensemble import RandomForestRegressor

        if self.base_estimator is None:
            self.base_estimator = RandomForestRegressor(random_state=42)

        # Fit selector
        self.selector_ = DominanceSelector(
            top_k=self.top_k,
            objective='regression',
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            config=self.config
        )
        X_selected = self.selector_.fit_transform(X, y)

        # Fit regressor on selected features
        self.regressor_ = self.base_estimator.fit(X_selected, y)

        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """
        Predict using selected features.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Features to predict on

        Returns
        -------
        y_pred : ndarray, shape (n_samples,)
            Predictions
        """
        check_is_fitted(self, ['selector_', 'regressor_'])
        X_selected = self.selector_.transform(X)
        return self.regressor_.predict(X_selected)

    def score(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> float:
        """
        Compute R² score.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Features
        y : array-like, shape (n_samples,)
            Target variable

        Returns
        -------
        score : float
            R² score
        """
        check_is_fitted(self, ['selector_', 'regressor_'])
        X_selected = self.selector_.transform(X)
        return self.regressor_.score(X_selected, y)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """
        Get output feature names.

        Returns
        -------
        feature_names_out : ndarray
            Names of selected features
        """
        check_is_fitted(self, 'selector_')
        return self.selector_.get_feature_names_out(input_features)


class DominanceClassifier(BaseEstimator, ClassifierMixin):
    """
    Classification with dominance-based feature selection.

    Combines DominanceSelector with a downstream classifier for
    automated feature selection and classification in one estimator.

    Parameters
    ----------
    base_estimator : estimator object
        Scikit-learn compatible classifier
    top_k : int, default=10
        Number of top features to select
    n_jobs : int, default=-1
        Number of parallel jobs
    verbose : int, default=0
        Verbosity level

    Attributes
    ----------
    selector_ : DominanceSelector
        Fitted feature selector
    classifier_ : estimator
        Fitted base classifier
    classes_ : ndarray
        Class labels

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from dominance_sklearn import DominanceClassifier
    >>>
    >>> clf = DominanceClassifier(
    ...     base_estimator=RandomForestClassifier(),
    ...     top_k=5
    ... )
    >>> clf.fit(X_train, y_train)
    >>> predictions = clf.predict(X_test)
    >>> probabilities = clf.predict_proba(X_test)
    """

    def __init__(
        self,
        base_estimator=None,
        top_k: int = 10,
        pseudo_r2: str = "nagelkerke",
        n_jobs: int = -1,
        verbose: int = 0,
        config: dict | Any | None = None,
    ):
        self.base_estimator = base_estimator
        self.top_k = top_k
        self.pseudo_r2 = pseudo_r2
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.config = config

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> DominanceClassifier:
        """
        Fit selector and classifier.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training features
        y : array-like, shape (n_samples,)
            Target variable (classification labels)

        Returns
        -------
        self : DominanceClassifier
            Fitted classifier instance
        """
        from sklearn.ensemble import RandomForestClassifier

        if self.base_estimator is None:
            self.base_estimator = RandomForestClassifier(random_state=42)

        # Fit selector with classification objective
        self.selector_ = DominanceSelector(
            top_k=self.top_k,
            objective='classification',
            pseudo_r2=self.pseudo_r2,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            config=self.config
        )
        X_selected = self.selector_.fit_transform(X, y)

        # Fit classifier on selected features
        self.classifier_ = self.base_estimator.fit(X_selected, y)
        self.classes_ = self.classifier_.classes_

        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Features to predict on

        Returns
        -------
        y_pred : ndarray, shape (n_samples,)
            Predicted class labels
        """
        check_is_fitted(self, ['selector_', 'classifier_'])
        X_selected = self.selector_.transform(X)
        return self.classifier_.predict(X_selected)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Features to predict on

        Returns
        -------
        proba : ndarray, shape (n_samples, n_classes)
            Class probabilities
        """
        check_is_fitted(self, ['selector_', 'classifier_'])
        X_selected = self.selector_.transform(X)
        return self.classifier_.predict_proba(X_selected)

    def score(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> float:
        """
        Compute accuracy score.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Features
        y : array-like, shape (n_samples,)
            True class labels

        Returns
        -------
        score : float
            Accuracy score
        """
        check_is_fitted(self, ['selector_', 'classifier_'])
        X_selected = self.selector_.transform(X)
        return self.classifier_.score(X_selected, y)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """
        Get output feature names.

        Returns
        -------
        feature_names_out : ndarray
            Names of selected features
        """
        check_is_fitted(self, 'selector_')
        return self.selector_.get_feature_names_out(input_features)


# Backward compatibility aliases
DominanceFeatureSelector = DominanceSelector
"""Alias for DominanceSelector for backward compatibility."""
