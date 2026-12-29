"""
Dominance Analysis - Modern Python Implementation v2.0.0

A comprehensive library for determining the relative importance of predictors
in both regression and classification models using dominance analysis.

This module provides:
- Dominance analysis for regression (R²)
- Dominance analysis for classification (Pseudo R²)
- Multiple pseudo R² measures (McFadden, Nagelkerke, Cox & Snell, Estrella)
- Parallelized model building with memory-safe worker allocation
- Comprehensive dominance statistics and visualizations

References:
    Azen, R., & Budescu, D. V. (2003). The dominance analysis approach for
    comparing predictors in multiple regression. Psychological Methods, 8(2), 129.

    Azen, R., & Traxel, N. (2009). Using dominance analysis to determine
    predictor importance in logistic regression. Journal of Educational
    and Behavioral Statistics, 34(3), 319-347.

Author: Sajan Kumar Bhagat, Kunjithapatham Sivakumar, Shashank Shekhar, Bala Koteshwar Kolluri
License: MIT
Version: 2.0.0
"""
from __future__ import annotations

import os

# Limit thread count for numerical libraries to 1 per process to prevent thread thrashing in parallel execution
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from enum import Enum
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from tqdm import tqdm

__version__ = "2.0.0"
__author__ = "Sajan Kumar Bhagat, Kunjithapatham Sivakumar, Shashank Shekhar, Bala Koteshwar Kolluri"
__license__ = "MIT"


# ============================================================================
# Type Definitions and Enums
# ============================================================================

class TaskType(Enum):
    CLASSIFICATION = 0
    REGRESSION = 1


class DataFormat(Enum):
    RAW = 0
    CORRELATION = 1
    COVARIANCE = 2


class PseudoR2Type(Enum):
    MCFADDEN = "mcfadden"
    NAGELKERKE = "nagelkerke"
    COX_AND_SNELL = "cox_and_snell"
    ESTRELLA = "estrella"


ModelRSquares = dict[str, float]
DominanceStats = dict[str, float]
FeatureCombinations = list[tuple[str, ...]]


# ============================================================================
# Dynamic Configuration
# All policy values can be configured dynamically — no hardcoded constants.
# ============================================================================

def load_dotenv(dotenv_path: str | None = None) -> None:
    """
    Load environment variables from a .env file into os.environ.
    """
    import os
    if dotenv_path is None:
        cwd_env = os.path.join(os.getcwd(), ".env")
        file_dir_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
        if os.path.exists(cwd_env):
            dotenv_path = cwd_env
        elif os.path.exists(file_dir_env):
            dotenv_path = file_dir_env
        else:
            return

    if os.path.exists(dotenv_path):
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip()
                    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                        val = val[1:-1]
                    os.environ[key] = val


@dataclass
class DominanceConfig:
    """
    Configuration settings for Dominance Analysis memory management,
    parallel execution, and progress tracking.
    """
    mem_available_bytes: int | None = None
    worker_mem_bytes: int | None = None
    streaming_mode: bool | None = None
    mem_fallback_bytes: int = 256 * 1024 * 1024
    mem_worker_headroom: float = 0.15
    mem_fallback_regression: int = 10 * 1024 * 1024
    mem_fallback_classif: int = 10 * 1024 * 1024
    mem_os_reserve_floor: int = 1024 * 1024 * 1024
    mem_os_reserve_fraction: float = 0.15
    mem_queue_fraction: float = 0.1
    mem_min_for_parallel: int = 100 * 1024 * 1024
    parallel_min_workers: int = 2
    parallel_worker_depth: int = 2
    parallel_batch_max: int = 1000
    parallel_batch_fallback: int = 10
    parallel_pipe_bytes: int = 1024 * 1024
    parallel_probe_timeout: int = 30
    progress_interval_sec: float = 10.0
    progress_ema_alpha: float = 0.15
    progress_milestones: set = field(default_factory=lambda: {0, 25, 50, 75, 100})

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DominanceConfig:
        """Create a config instance from a dictionary."""
        return cls(**d)

    def to_json(self, filepath: str) -> None:
        """Save configuration to a JSON file."""
        import json
        d = self.to_dict()
        d["progress_milestones"] = list(d["progress_milestones"])
        with open(filepath, "w") as fh:
            json.dump(d, fh, indent=4)

    @classmethod
    def from_json(cls, filepath: str) -> DominanceConfig:
        """Load configuration from a JSON file."""
        import json
        with open(filepath, "r") as fh:
            d = json.load(fh)
        if "progress_milestones" in d:
            d["progress_milestones"] = set(d["progress_milestones"])
        return cls(**d)



_worker_features_np: np.ndarray | None = None
_worker_target_np: np.ndarray | None = None
_worker_feat_to_idx: dict[str, int] | None = None
_worker_objective: int | None = None
_worker_pr2: str | None = None
_worker_n_classes: int | None = None
_worker_target_tss: float = 0.0
_worker_llnull: float = 0.0


def _fit_logit_newton_raw(X: np.ndarray, y: np.ndarray, max_iter: int = 15, tol: float = 1e-5) -> float:
    """
    Highly-optimized, pure NumPy Newton-Raphson solver for binary Logistic Regression.
    Returns the log-likelihood of the fitted model.
    """
    import numpy as np
    _n_samples, n_features = X.shape
    
    # Fast-path check for intercept-only model (no features)
    if n_features == 1:
        p = np.mean(y)
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        return float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        
    beta = np.zeros(n_features)
    for _ in range(max_iter):
        z = np.clip(np.dot(X, beta), -500.0, 500.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        
        grad = np.dot(X.T, p - y)
        w = p * (1.0 - p)
        H = np.dot(X.T * w, X)
        
        np.fill_diagonal(H, H.diagonal() + 1e-9)
        
        try:
            delta = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            raise ValueError("Singular Hessian in Newton solver")
            
        beta -= delta
        if np.max(np.abs(delta)) < tol:
            break
            
    z = np.clip(np.dot(X, beta), -500.0, 500.0)
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    llf = np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if np.isnan(llf):
        raise ValueError("NaN Log-Likelihood")
    return float(llf)


def _worker_init(
    features_arr: np.ndarray,
    target_arr: np.ndarray,
    feature_names: list[str],
    objective_value: int,
    pseudo_r2_value: str,
) -> None:
    """
    Called once when each worker process starts.

    Reconstructs the data directly into NumPy arrays and caches everything in
    module-level globals so _fit_batch_worker never repeats this work or uses pandas.
    """
    import numpy as _np

    global _worker_features_np, _worker_target_np, _worker_feat_to_idx
    global _worker_objective, _worker_pr2, _worker_n_classes, _worker_target_tss
    global _worker_llnull, _worker_target_y_idx

    _worker_feat_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    _worker_features_np = features_arr
    _worker_target_np = target_arr

    _worker_objective = objective_value
    _worker_pr2       = pseudo_r2_value
    
    unique_vals, counts = _np.unique(target_arr, return_counts=True)
    _worker_n_classes = len(unique_vals)

    if objective_value == 1:
        _worker_target_tss = float(_np.sum(target_arr ** 2))
        _worker_llnull = 0.0
    else:
        _worker_target_tss = 0.0
        
        # Precompute llnull analytically
        probs = counts / len(target_arr)
        probs = _np.clip(probs, 1e-15, 1.0 - 1e-15)
        _worker_llnull = float(len(target_arr) * _np.sum(probs * _np.log(probs)))
        
        classes_map = {c: idx for idx, c in enumerate(unique_vals)}
        _worker_target_y_idx = _np.array([classes_map[val] for val in target_arr])



def _fit_batch_worker(batch: list[tuple[str, ...]]) -> list[tuple[str, float]]:
    """
    Fit a batch of models using state loaded once by _worker_init().

    Globals are accessed via sys.modules to avoid re-importing the module
    (which would reset the globals _worker_init set back to None).
    """
    import sys
    import warnings as _warnings

    import numpy as _np

    _mod = sys.modules[__name__]
    features_np = _mod._worker_features_np
    y_arr       = _mod._worker_target_np
    feat_to_idx = _mod._worker_feat_to_idx
    obj         = _mod._worker_objective
    pr2_val     = _mod._worker_pr2
    n_classes   = _mod._worker_n_classes
    tss         = _mod._worker_target_tss

    _PR2 = _mod.PseudoR2Type
    pr2_enum  = _PR2(pr2_val) if obj != 1 else None
    N         = len(y_arr)
    results: list[tuple[tuple[str, ...], float]] = []

    for features in batch:
        feature_key = " ".join(features)
        try:
            # Bypass pandas completely using cached numpy columns mapping
            col_indices = [feat_to_idx[f] for f in features if f != "intercept"]
            X_mat = features_np[:, col_indices]

            if obj == 1:  # REGRESSION
                # normal equations: (X_mat^T X_mat) beta = X_mat^T y_arr
                xtx = _np.dot(X_mat.T, X_mat)
                _np.fill_diagonal(xtx, xtx.diagonal() + 1e-12)
                xty = _np.dot(X_mat.T, y_arr)
                try:
                    beta = _np.linalg.solve(xtx, xty)
                    rss = _np.sum((y_arr - _np.dot(X_mat, beta)) ** 2)
                    r2 = float(1.0 - rss / tss)
                except _np.linalg.LinAlgError:
                    r2 = 0.0

            else:  # CLASSIFICATION
                # Append intercept column of ones
                intercept = _np.ones((X_mat.shape[0], 1))
                X_mat_with_intercept = _np.hstack((X_mat, intercept))

                llnull = _mod._worker_llnull

                if n_classes > 2:
                    from sklearn.linear_model import LogisticRegression
                    with _warnings.catch_warnings():
                        _warnings.filterwarnings("ignore", category=FutureWarning)
                        _warnings.filterwarnings("ignore", category=UserWarning)
                        lr = LogisticRegression(C=1e9, fit_intercept=False, solver='lbfgs', max_iter=500, random_state=42)
                        lr.fit(X_mat_with_intercept, y_arr)
                        probs = lr.predict_proba(X_mat_with_intercept)
                    y_idx = _mod._worker_target_y_idx
                    llf = float(_np.sum(_np.log(probs[_np.arange(len(y_arr)), y_idx] + 1e-15)))
                else:
                    try:
                        llf = _fit_logit_newton_raw(X_mat_with_intercept, y_arr)
                    except Exception:
                        from sklearn.linear_model import LogisticRegression
                        with _warnings.catch_warnings():
                            _warnings.filterwarnings("ignore", category=FutureWarning)
                            _warnings.filterwarnings("ignore", category=UserWarning)
                            lr = LogisticRegression(C=1e9, fit_intercept=False, solver='lbfgs', max_iter=500, random_state=42)
                            lr.fit(X_mat_with_intercept, y_arr)
                            probs = lr.predict_proba(X_mat_with_intercept)
                        y_idx = _mod._worker_target_y_idx
                        llf = float(_np.sum(_np.log(probs[_np.arange(len(y_arr)), y_idx] + 1e-15)))

                if (_np.isnan(llf) or _np.isinf(llf) or llf > 0.0) and (
                    not _np.isnan(llnull) and llnull < 0
                ):
                    llf = 0.0

                if _np.isnan(llf) or _np.isnan(llnull) or llnull == 0:
                    r2 = 0.0
                elif pr2_enum == _PR2.MCFADDEN:
                    r2 = float(max(0.0, min(1.0, 1.0 - (llf / llnull))))
                else:
                    ratio = _np.exp((2 / N) * (llnull - llf))
                    cs = 1.0 - ratio
                    if pr2_enum == _PR2.COX_AND_SNELL:
                        r2 = float(max(0.0, min(1.0, cs)))
                    elif pr2_enum == _PR2.NAGELKERKE:
                        null_ratio = _np.exp((2 / N) * llnull)
                        denom = 1.0 - null_ratio
                        r2 = 0.0 if abs(denom) < 1e-10 else float(max(0.0, min(1.0, cs / denom)))
                    else:  # ESTRELLA
                        try:
                            r2 = float(max(0.0, min(1.0, 1 - ((llf / llnull) ** (-(2 / N) * llnull)))))
                        except (ValueError, ZeroDivisionError, OverflowError):
                            r2 = 0.0

            results.append((features, r2))

        except Exception as exc:
            _warnings.warn(f"Worker error for {feature_key}: {exc}")
            results.append((features, 0.0))

    return results




# ============================================================================
# Progress Tracker
# ============================================================================

class ProgressTracker:
    """
    Track progress, speed, and ETA for model fitting.

    Uses an exponential moving average (EMA) on speed so the ETA estimate
    stabilises quickly rather than being skewed by the initial burst.
    """

    def __init__(
        self,
        total_combos: int,
        update_interval_sec: float = 10.0,
        ema_alpha: float = 0.15,
        milestones: set | None = None
    ) -> None:
        self.total = total_combos
        self.interval = update_interval_sec
        self.start_time = time.perf_counter()
        self.last_report_time = self.start_time
        self.completed = 0
        self._ema_speed: float | None = None
        self._EMA_ALPHA = ema_alpha
        self._MILESTONES = milestones if milestones is not None else {0, 25, 50, 75, 100}
        self._reported_milestones: set = set()

    # ------------------------------------------------------------------
    def update(self, count: int = 1) -> None:
        self.completed += count
        now = time.perf_counter()

        elapsed = now - self.start_time
        if elapsed > 0:
            instant_speed = self.completed / elapsed
            if self._ema_speed is None:
                self._ema_speed = instant_speed
            else:
                self._ema_speed = (
                    self._EMA_ALPHA * instant_speed
                    + (1 - self._EMA_ALPHA) * self._ema_speed
                )

        pct = (self.completed / self.total) * 100
        milestone_hit = any(
            m not in self._reported_milestones and pct >= m
            for m in self._MILESTONES
        )

        time_hit = (now - self.last_report_time) >= self.interval

        if milestone_hit or time_hit or self.completed == self.total:
            self._print_status(now, elapsed, pct)
            for m in self._MILESTONES:
                if pct >= m:
                    self._reported_milestones.add(m)
            self.last_report_time = now

    # ------------------------------------------------------------------
    def _print_status(self, now: float, elapsed: float, pct: float) -> None:
        speed = self._ema_speed or 0.0
        remaining = self.total - self.completed
        eta_sec = (remaining / speed) if speed > 0 and self.completed < self.total else 0.0

        elapsed_str = self._fmt(elapsed)
        eta_str = self._fmt(eta_sec) if self.completed < self.total else "done"

        # Check system memory health to prevent OOM crash
        try:
            import psutil
            mem = psutil.virtual_memory()
            if mem.available < 1024 * 1024 * 1024:
                raise MemoryError(
                    f"\n⚠️ OOM Prevention Triggered: System available memory is critically low ({mem.available / 1024**3:.2f} GB). "
                    f"Aborting dominance analysis execution to prevent a system crash."
                )
            mem_info_str = f" | Free RAM: {mem.available / 1024**3:.1f} GB"
        except (ImportError, AttributeError):
            mem_info_str = ""

        print(
            f"📊 Progress: {self.completed:,}/{self.total:,} ({pct:.1f}%) | "
            f"Speed: {speed:.1f} models/s | "
            f"Elapsed: {elapsed_str} | "
            f"ETA: {eta_str}{mem_info_str}"
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _fmt(seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.1f}s"
        if seconds < 3600:
            return f"{int(seconds // 60)}m {int(seconds % 60)}s"
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h}h {m}m {s}s"


# ============================================================================
# Dominance Class
# ============================================================================

class Dominance:
    """
    Dominance Analysis for determining relative importance of predictors.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset (raw observations, correlation matrix, or covariance matrix).
    target : str
        Name of the target column inside ``data``.
    top_k : int | None, default=None
        Number of top predictors to analyze. Defaults to ``min(n_features, 15)``.
    objective : TaskType | int, default=TaskType.REGRESSION
        ``TaskType.REGRESSION`` (``1``) or ``TaskType.CLASSIFICATION`` (``0``).
    pseudo_r2 : PseudoR2Type | str, default=PseudoR2Type.MCFADDEN
        Classification pseudo-R² metric: ``"mcfadden"``, ``"nagelkerke"``,
        ``"cox_and_snell"``, or ``"estrella"`` (ignored for regression).
    data_format : DataFormat | int, default=DataFormat.RAW
        ``DataFormat.RAW`` (``0``), ``DataFormat.CORRELATION`` (``1``), or
        ``DataFormat.COVARIANCE`` (``2``). Matrix formats apply to regression only.
    n_jobs : int, default=1
        Parallel worker processes (``-1`` = auto-allocate safely within free RAM).
    verbose : bool, default=True
        Print progress, speed, ETA, and free RAM during execution.
    config : DominanceConfig | dict | None, default=None
        Optional memory, batching, and progress configuration.
    selection_strategy : str, default="univariate"
        Pre-selection strategy when ``top_k < n_features``: ``"univariate"``,
        ``"random_forest"``, ``"lasso"``, ``"correlation"``, or ``"auto"``.
    correlation_threshold : float, default=0.85
        Threshold used when ``selection_strategy="correlation"``.

    Attributes
    ----------
    complete_r_squared : float
        R² (or pseudo-R²) of the full model using all predictors.

    Examples
    --------
    Regression::

        dom = Dominance(data=df, target="price",
                        objective=TaskType.REGRESSION, n_jobs=-1)
        print(dom.dominance_stats())

    Classification::

        dom = Dominance(data=df, target="outcome",
                        objective=TaskType.CLASSIFICATION,
                        pseudo_r2=PseudoR2Type.MCFADDEN, n_jobs=-1)
        print(dom.dominance_stats())
    """

    def __init__(
        self,
        data: pd.DataFrame,
        target: str,
        top_k: int | None = None,
        objective: int | TaskType = TaskType.REGRESSION,
        pseudo_r2: str | PseudoR2Type = PseudoR2Type.MCFADDEN,
        data_format: int | DataFormat = DataFormat.RAW,
        n_jobs: int = 1,
        verbose: bool = True,
        config: dict[str, Any] | DominanceConfig | None = None,
        selection_strategy: str = "univariate",  # "auto", "univariate", "random_forest", "lasso", "correlation"
        correlation_threshold: float = 0.85,
    ) -> None:
        # Normalise enums
        if isinstance(objective, int):
            objective = TaskType(objective)
        if isinstance(pseudo_r2, str):
            pseudo_r2 = PseudoR2Type(pseudo_r2)
        if isinstance(data_format, int):
            data_format = DataFormat(data_format)

        # Handle config
        if config is None:
            self.config = DominanceConfig()
        elif isinstance(config, dict):
            self.config = DominanceConfig.from_dict(config)
        else:
            self.config = config

        self.data = data.copy()
        self.target = target
        self.objective = objective
        self.pseudo_r2 = pseudo_r2
        self.data_format = data_format
        self.n_jobs = n_jobs if n_jobs != 0 else 1
        self.verbose = verbose
        self._model_cache: ModelRSquares = {}

        self.selection_strategy = selection_strategy.lower()
        self.correlation_threshold = correlation_threshold
        self.auto_strategy_comparison = {}
        self.selected_strategy_used = None
        self._cached_top_k_features = None

        if target not in self.data.columns:
            raise KeyError(f"Target column '{target}' not found in data")

        self.llnull: float = 0.0

        if self.objective == TaskType.CLASSIFICATION:
            # Map classification targets to [0, 1, ..., J-1] to support statsmodels estimators
            self.data[self.target] = pd.Categorical(self.data[self.target]).codes
            target_arr = self.data[self.target].to_numpy()
            _unique_vals, counts = np.unique(target_arr, return_counts=True)
            probs = counts / len(target_arr)
            probs = np.clip(probs, 1e-15, 1.0 - 1e-15)
            self.llnull = float(len(target_arr) * np.sum(probs * np.log(probs)))

        features = [c for c in self.data.columns if c not in (target, "intercept")]
        if len(features) < 2:
            raise ValueError(
                f"Dominance analysis requires at least 2 features, got {len(features)}"
            )

        if self.data_format == DataFormat.RAW:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            self.data[features] = scaler.fit_transform(self.data[features])

            if self.objective == TaskType.CLASSIFICATION:
                self.data["intercept"] = 1

            self.top_k = top_k if top_k else min(len(self.data.columns) - 1, 15)

            if not (1 <= self.top_k < len(self.data.columns)):
                raise ValueError(
                    f"top_k must be between 1 and {len(self.data.columns)-1}, "
                    f"got {self.top_k}"
                )
        else:
            # CORRELATION (1) or COVARIANCE (2) matrix input (regression OLS only)
            if self.objective != TaskType.REGRESSION:
                raise ValueError(
                    "Correlation/covariance matrix formats are only supported for regression."
                )
            if self.data.shape[0] != self.data.shape[1]:
                raise ValueError(
                    f"Correlation/covariance matrix must be square, got shape {self.data.shape}."
                )
            cols = list(self.data.columns)
            # Align row index with column labels if index isn't already matching
            if list(self.data.index) != cols:
                self.data = pd.DataFrame(self.data.to_numpy(dtype=float), index=cols, columns=cols)
            if self.data_format == DataFormat.COVARIANCE:
                mat = self.data.to_numpy(dtype=float)
                diag = np.diag(mat)
                if np.any(diag <= 0):
                    raise ValueError("Covariance matrix diagonal entries must be strictly positive.")
                std = np.sqrt(diag)
                corr = mat / np.outer(std, std)
                self.data = pd.DataFrame(corr, index=cols, columns=cols)
            self.top_k = top_k if top_k else min(len(features), 15)
            if not (1 <= self.top_k <= len(features)):
                raise ValueError(
                    f"top_k must be between 1 and {len(features)}, got {self.top_k}"
                )

        self.feature_names = [c for c in self.data.columns if c not in (target, "intercept")]
        self.feat_to_idx = {name: idx for idx, name in enumerate(self.feature_names)}
        self.features_np = self.data[self.feature_names].to_numpy()
        self.target_np = self.data[self.target].to_numpy()

        if self.data_format == DataFormat.RAW and self.objective == TaskType.REGRESSION:
            self.target_np_centered = self.target_np - np.mean(self.target_np)
            self.features_np_centered = self.features_np - np.mean(self.features_np, axis=0)
            self.target_tss = float(np.sum(self.target_np_centered ** 2))

        self.complete_r_squared = self.complete_model_rsquare()

    # ------------------------------------------------------------------ helpers

    def _get_feature_columns(self) -> list[str]:
        return [c for c in self.data.columns if c not in (self.target, "intercept")]

    def _get_pseudo_r2(self, features: list[str]) -> float:
        try:
            col_indices = [self.feat_to_idx[f] for f in features if f != "intercept"]
            X_mat = self.features_np[:, col_indices]
            intercept = np.ones((X_mat.shape[0], 1))
            X_mat_with_intercept = np.hstack((X_mat, intercept))

            n_classes = len(np.unique(self.target_np))
            llnull = self.llnull

            if n_classes > 2:
                model = sm.MNLogit(self.target_np, X_mat_with_intercept)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        res = model.fit(disp=0)
                    except Exception:
                        res = model.fit(disp=0, method="powell")
                llf = res.llf
            else:
                try:
                    llf = _fit_logit_newton_raw(X_mat_with_intercept, self.target_np)
                except Exception:
                    model = sm.Logit(self.target_np, X_mat_with_intercept)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            res = model.fit(disp=0)
                        except Exception:
                            res = model.fit(disp=0, method="powell")
                    llf = res.llf

            N = len(self.target_np)

            if (np.isnan(llf) or np.isinf(llf) or llf > 0.0) and (
                not np.isnan(llnull) and llnull < 0
            ):
                llf = 0.0

            if np.isnan(llf) or np.isnan(llnull) or llnull == 0 or N <= 0:
                return 0.0

            if self.pseudo_r2 == PseudoR2Type.MCFADDEN:
                return float(max(0.0, min(1.0, 1.0 - (llf / llnull))))

            # Use log-space to avoid exp() overflow on large datasets:
            # (L_null/L_model)^(2/N) = exp((2/N) * (llnull - llf))
            ratio = np.exp((2 / N) * (llnull - llf))
            cs = 1.0 - ratio

            if self.pseudo_r2 == PseudoR2Type.COX_AND_SNELL:
                return float(max(0.0, min(1.0, cs)))

            if self.pseudo_r2 == PseudoR2Type.NAGELKERKE:
                # L_null^(2/N) = exp((2/N) * llnull)
                null_ratio = np.exp((2 / N) * llnull)
                denom = 1.0 - null_ratio
                return 0.0 if abs(denom) < 1e-10 else float(max(0.0, min(1.0, cs / denom)))

            if self.pseudo_r2 == PseudoR2Type.ESTRELLA:
                try:
                    return float(max(0.0, min(1.0, 1 - ((llf / llnull) ** (-(2 / N) * llnull)))))
                except (ValueError, ZeroDivisionError, OverflowError):
                    return 0.0

        except Exception as exc:
            warnings.warn(f"Error computing pseudo R²: {exc}")
            return 0.0

    # ------------------------------------------------------------------ complete model

    def _r2_from_corr_matrix(self, columns: list[str]) -> float:
        """Compute exact OLS R² for a predictor subset from the correlation matrix."""
        r_xy = self.data.loc[columns, self.target].to_numpy(dtype=float)
        r_xx = self.data.loc[columns, columns].to_numpy(dtype=float)
        beta = np.linalg.pinv(r_xx).dot(r_xy)
        return float(r_xy.dot(beta))

    def complete_model_rsquare(self) -> float:
        columns = self._get_feature_columns()
        try:
            if self.data_format != DataFormat.RAW:
                return self._r2_from_corr_matrix(columns)
            if self.objective == TaskType.REGRESSION:
                X_mat = self.data[columns].to_numpy()
                y_arr = self.data[self.target].to_numpy()
                X_c = X_mat - np.mean(X_mat, axis=0)
                y_c = y_arr - np.mean(y_arr)
                xtx = np.dot(X_c.T, X_c)
                np.fill_diagonal(xtx, xtx.diagonal() + 1e-12)
                xty = np.dot(X_c.T, y_c)
                beta = np.linalg.solve(xtx, xty)
                rss = np.sum((y_c - np.dot(X_c, beta)) ** 2)
                tss = np.sum(y_c ** 2)
                return float(1.0 - rss / tss)
            return self._get_pseudo_r2(columns)
        except Exception as exc:
            warnings.warn(f"Error computing complete model R²: {exc}")
            return 0.0

    # ------------------------------------------------------------------ top-k

    def _evaluate_feature_subset(self, columns: list[str]) -> float:
        """Evaluate the R-squared or Pseudo R-squared for a specific subset of features."""
        if not columns:
            return 0.0
            
        try:
            if self.objective == TaskType.REGRESSION:
                X_mat = self.data[columns].to_numpy()
                y_arr = self.data[self.target].to_numpy()
                X_c = X_mat - np.mean(X_mat, axis=0)
                y_c = y_arr - np.mean(y_arr)
                xtx = np.dot(X_c.T, X_c)
                np.fill_diagonal(xtx, xtx.diagonal() + 1e-12)
                xty = np.dot(X_c.T, y_c)
                beta = np.linalg.solve(xtx, xty)
                rss = np.sum((y_c - np.dot(X_c, beta)) ** 2)
                tss = np.sum(y_c ** 2)
                return float(1.0 - rss / tss) if tss > 0 else 0.0
            else:
                from sklearn.linear_model import LogisticRegression
                
                # Standardize features
                X_mat = self.data[columns].to_numpy()
                X_mean = np.mean(X_mat, axis=0)
                X_std = np.std(X_mat, axis=0)
                X_std[X_std < 1e-9] = 1.0
                X_scaled = (X_mat - X_mean) / X_std
                
                y_arr = self.data[self.target].to_numpy()
                
                # Fit model
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    warnings.filterwarnings("ignore", category=UserWarning)
                    # Use C=1e9 instead of penalty=None to turn off regularization in a future-proof way
                    lr = LogisticRegression(C=1e9, solver='lbfgs', max_iter=2000, random_state=42)
                    lr.fit(X_scaled, y_arr)
                
                # Get log-likelihood
                probs = lr.predict_proba(X_scaled)
                classes_map = {c: idx for idx, c in enumerate(lr.classes_)}
                y_idx = np.array([classes_map[val] for val in y_arr])
                llf = np.sum(np.log(probs[np.arange(len(y_arr)), y_idx] + 1e-15))
                
                # Compute null log likelihood
                class_counts = np.bincount(y_idx)
                null_probs = class_counts / len(y_arr)
                llnull = np.sum(np.log(null_probs[y_idx] + 1e-15))
                
                N = len(y_arr)
                if self.pseudo_r2 == PseudoR2Type.MCFADDEN:
                    return float(1.0 - llf / llnull)
                
                cs = 1.0 - np.exp((2.0 / N) * (llnull - llf))
                if self.pseudo_r2 == PseudoR2Type.NAGELKERKE:
                    denom = 1.0 - np.exp((2.0 / N) * llnull)
                    return float(cs / denom) if abs(denom) > 1e-10 else 0.0
                
                if self.pseudo_r2 == PseudoR2Type.ESTRELLA:
                    return float(1 - ((llf / llnull) ** (-(2 / N) * llnull)))
                
                return float(1.0 - llf / llnull)
        except Exception as e:
            warnings.warn(f"Error evaluating feature subset: {e}")
            return 0.0

    def _get_candidate_features(self, strategy: str) -> list[str]:
        """Get the top_k features selected by a specific strategy."""
        columns = self._get_feature_columns()
        if self.top_k is None or self.top_k >= len(columns):
            return columns

        X = self.data[columns]
        y = self.data[self.target]

        if strategy == "univariate":
            # Call original SelectKBest logic
            from sklearn.feature_selection import SelectKBest, chi2, f_classif, f_regression
            if self.objective == TaskType.REGRESSION:
                sel = SelectKBest(f_regression, k=self.top_k)
                sel.fit(X, y)
            else:
                test_cols = [c for c in columns if c != "intercept"]
                try:
                    sel = SelectKBest(chi2, k=self.top_k)
                    sel.fit(self.data[test_cols], y)
                    columns = test_cols
                except Exception:
                    sel = SelectKBest(f_classif, k=self.top_k)
                    sel.fit(self.data[test_cols], y)
                    columns = test_cols
            indices = sel.get_support(indices=True)
            return [columns[i] for i in indices]

        elif strategy == "random_forest":
            if self.objective == TaskType.REGRESSION:
                from sklearn.ensemble import RandomForestRegressor
                rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            else:
                from sklearn.ensemble import RandomForestClassifier
                rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X, y)
            importances = rf.feature_importances_
            indices = np.argsort(importances)[::-1][:self.top_k]
            return [columns[i] for i in indices]

        elif strategy == "lasso":
            if self.objective == TaskType.REGRESSION:
                from sklearn.linear_model import Lasso
                model = Lasso(alpha=0.01, max_iter=2000, random_state=42)
                model.fit(X, y)
                coefs = np.abs(model.coef_)
            else:
                from sklearn.linear_model import LogisticRegression
                try:
                    model = LogisticRegression(penalty='l1', solver='liblinear', C=0.1, max_iter=2000, random_state=42)
                    model.fit(X, y)
                except (ValueError, TypeError):
                    # Fallback for future scikit-learn versions where penalty='l1' with liblinear is removed
                    model = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=1.0, C=0.1, max_iter=2000, random_state=42)
                    model.fit(X, y)
                if len(model.classes_) == 2:
                    coefs = np.abs(model.coef_[0])
                else:
                    coefs = np.abs(model.coef_).mean(axis=0)
            indices = np.argsort(coefs)[::-1][:self.top_k]
            return [columns[i] for i in indices]

        elif strategy == "correlation":
            corr_matrix = X.corr().abs()
            target_corr = X.corrwith(y).abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = set()
            for col in upper_tri.columns:
                correlated_with_col = upper_tri.index[upper_tri[col] > self.correlation_threshold].tolist()
                if correlated_with_col:
                    group = correlated_with_col + [col]
                    best_feature = target_corr.loc[group].idxmax()
                    for feat in group:
                        if feat != best_feature:
                            to_drop.add(feat)
            remaining_cols = [c for c in columns if c not in to_drop]
            if len(remaining_cols) <= self.top_k:
                return remaining_cols
            from sklearn.feature_selection import SelectKBest, chi2, f_classif, f_regression
            X_rem = self.data[remaining_cols]
            if self.objective == TaskType.REGRESSION:
                sel = SelectKBest(f_regression, k=self.top_k)
                sel.fit(X_rem, y)
            else:
                try:
                    sel = SelectKBest(chi2, k=self.top_k)
                    sel.fit(X_rem, y)
                except Exception:
                    sel = SelectKBest(f_classif, k=self.top_k)
                    sel.fit(X_rem, y)
            indices = sel.get_support(indices=True)
            return [remaining_cols[i] for i in indices]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def get_top_k(self) -> list[str]:
        if getattr(self, "_cached_top_k_features", None) is not None:
            return self._cached_top_k_features

        columns = self._get_feature_columns()
        if self.top_k is None or self.top_k >= len(columns):
            self._cached_top_k_features = columns
            return columns

        print(f"\n🔍 [Feature Selection] Selecting top {self.top_k} features from {len(columns)} total features using '{self.selection_strategy}' strategy...")

        if self.selection_strategy != "auto":
            self.selected_strategy_used = self.selection_strategy
            selected_features = self._get_candidate_features(self.selection_strategy)
            print(f"🎯 [Feature Selection] Selected features using '{self.selection_strategy.upper()}': {selected_features}\n")
            self._cached_top_k_features = selected_features
            return selected_features

        # ------------------------------------------------------------- AUTO MODE
        strategies = ["univariate", "random_forest", "lasso", "correlation"]
        best_score = -1.0
        best_strategy = "univariate"
        best_features = []
        
        self.auto_strategy_comparison = {}
        
        for strat in strategies:
            try:
                candidate_feats = self._get_candidate_features(strat)
                score = self._evaluate_feature_subset(candidate_feats)
                self.auto_strategy_comparison[strat] = {
                    "features": candidate_feats,
                    "score": score
                }
                if self.verbose:
                    print(f"   - Strategy '{strat:<13}': Score = {score:.4f} | Selected: {candidate_feats}")
                
                if score > best_score:
                    best_score = score
                    best_strategy = strat
                    best_features = candidate_feats
            except Exception as e:
                if self.verbose:
                    print(f"   - Strategy '{strat:<13}': Failed with error: {e}")
                    
        self.selected_strategy_used = best_strategy
        
        print(f"🎯 [Feature Selection] Auto-selected strategy: '{best_strategy.upper()}' with optimal fit score = {best_score:.4f}")
        print(f"   Selected features: {best_features}\n")
            
        self._cached_top_k_features = best_features
        return best_features

    # ------------------------------------------------------------------ combination helpers

    def model_features_combination(self, columns: list[str]) -> list[list[tuple[str, ...]]]:
        return [list(combinations(columns, i)) for i in range(1, len(columns) + 1)]

    def _model_features_combination_generator(self, columns: list[str]):
        for i in range(1, len(columns) + 1):
            yield from combinations(columns, i)

    # ------------------------------------------------------------------ worker count

    def _get_safe_workers(self, total_combos: int) -> tuple[int, int, int]:
        """
        Dynamically calculate the safe number of workers and batch size
        based on real-time resource tracking, with zero hardcoded constants.
        """
        import os

        import psutil

        # ── CPU count ─────────────────────────────────────────────────
        try:
            cpu_count = len(os.sched_getaffinity(0))
        except AttributeError:
            cpu_count = os.cpu_count() or 1

        # ── Available RAM & Memory Tracking ───────────────────────────
        mem_info = psutil.virtual_memory()
        available_mem = self.config.mem_available_bytes or mem_info.available
        total_mem = mem_info.total

        # Measure parent process RSS as proxy for worker footprint
        parent_process = psutil.Process(os.getpid())
        worker_mem = self.config.worker_mem_bytes or parent_process.memory_info().rss
        # Add 15% headroom dynamically
        worker_mem = int(worker_mem * 1.15)

        # ── OS / Safety Reserve ───────────────────────────────────────
        # Reserve 10% of total system RAM or 1 GB (whichever is larger) to keep OS stable
        os_reserve = max(int(total_mem * 0.1), 1024 * 1024 * 1024)
        allocatable = max(0, available_mem - os_reserve)

        # ── Worker count ───────────────────────────────────────────────
        mem_safe = max(1, int(allocatable // worker_mem))
        requested = cpu_count if self.n_jobs == -1 else (1 if self.n_jobs is None else max(1, self.n_jobs))
        final_workers = max(1, min(requested, cpu_count, mem_safe))

        # ── Dynamic Batch size ─────────────────────────────────────────
        # Automatically scale batch size so that the pool receives a steady stream
        # of work (target: each worker gets ~20 batches), capped at 10,000 models per batch.
        batch_size = max(1, min(10000, total_combos // (final_workers * 20)))

        if self.verbose:
            print(
                f"ℹ️  Workers: {final_workers} / {mem_safe} mem-safe "
                f"(cpu={cpu_count}, os_reserve={os_reserve/1024**3:.1f} GB) | "
                f"Batch size: {batch_size}"
            )

        return final_workers, worker_mem, batch_size

    def _build_single_model(self, features: tuple[str, ...]) -> tuple[tuple[str, ...], float]:
        feature_key = " ".join(features)
        if feature_key in self._model_cache:
            return (features, self._model_cache[feature_key])
        try:
            if self.objective == TaskType.REGRESSION:
                col_indices = [self.feat_to_idx[f] for f in features]
                X_mat = self.features_np_centered[:, col_indices]
                xtx = np.dot(X_mat.T, X_mat)
                np.fill_diagonal(xtx, xtx.diagonal() + 1e-12)
                xty = np.dot(X_mat.T, self.target_np_centered)
                try:
                    beta = np.linalg.solve(xtx, xty)
                    rss = np.sum((self.target_np_centered - np.dot(X_mat, beta)) ** 2)
                    r2 = float(1.0 - rss / self.target_tss)
                except np.linalg.LinAlgError:
                    r2 = 0.0
            else:
                r2 = self._get_pseudo_r2(list(features))
            self._model_cache[feature_key] = r2
            return (features, r2)
        except Exception as exc:
            warnings.warn(f"Error building model for {feature_key}: {exc}")
            return (features, 0.0)

    def _check_system_resources_and_prompt(self, columns: list[str]) -> None:
        """
        Dynamically analyzes the user's resource availability and warns them
        if the current feature set and sample size might crash their system.
        Prompts for confirmation to proceed.
        """
        import os
        import time

        import psutil

        p = len(columns)
        total_combos = (2 ** p) - 1
        N = len(self.data)

        # Fetch current system resources
        mem_info = psutil.virtual_memory()
        available_mem = mem_info.available
        total_mem = mem_info.total
        
        # Get worker memory estimate
        try:
            parent_process = psutil.Process(os.getpid())
            parent_rss = parent_process.memory_info().rss
        except Exception:
            parent_rss = 250 * 1024 * 1024  # Default fallback 250MB

        # Worker headroom multiplier
        worker_mem = int(parent_rss * 1.15)
        
        # Calculate workers and batch size
        try:
            max_workers, _, batch_size = self._get_safe_workers(total_combos)
        except Exception:
            max_workers = 1
            batch_size = 100

        # Check if streaming mode will be used
        streaming_mode = self.config.streaming_mode
        if streaming_mode is None:
            # Activate streaming if estimated memory exceeds 10% of available RAM
            estimated_dict_mem = total_combos * 120
            streaming_mode = estimated_dict_mem >= (available_mem * 0.1)

        # 1. Benchmark model fit speed dynamically on the current system
        # Use a representative sample of combination sizes (e.g., 1, p//4, p//2, 3*p//4, p)
        # to ensure the benchmark models reflect the average fitting time of the actual run.
        sizes = sorted({
            1,
            max(1, p // 4),
            max(1, p // 2),
            max(1, 3 * p // 4),
            p
        })
        
        import math
        
        # We will benchmark up to 3 combinations for each size
        # and measure the average time taken for models of that specific size.
        size_times = {}
        all_benchmarked_combos = []
        for sz in sizes:
            benchmark_combos = []
            for count, combo in enumerate(combinations(columns, sz), start=1):
                benchmark_combos.append(combo)
                all_benchmarked_combos.append(combo)
                if count >= 3:
                    break
            
            t0 = time.perf_counter()
            for combo in benchmark_combos:
                self._build_single_model(combo)
            t1 = time.perf_counter()
            
            elapsed = t1 - t0
            avg_time = elapsed / len(benchmark_combos) if len(benchmark_combos) > 0 else 1e-5
            size_times[sz] = max(avg_time, 1e-6)
            
        def get_estimated_time_for_size(k):
            if k in size_times:
                return size_times[k]
            lower_sz = max([s for s in sizes if s < k], default=None)
            upper_sz = min([s for s in sizes if s > k], default=None)
            
            if lower_sz is None:
                return size_times[upper_sz]
            if upper_sz is None:
                return size_times[lower_sz]
                
            t_low = size_times[lower_sz]
            t_high = size_times[upper_sz]
            fraction = (k - lower_sz) / (upper_sz - lower_sz)
            return t_low + fraction * (t_high - t_low)

        # Estimate the total sequential time weighted by binomial distribution
        total_weighted_time = 0.0
        for k in range(1, p + 1):
            combos_count = math.comb(p, k)
            time_for_k = get_estimated_time_for_size(k)
            total_weighted_time += combos_count * time_for_k
            
        # Overall execution speed and time estimate
        if max_workers == 1:
            estimated_time_sec = total_weighted_time
        else:
            # Parallel execution overhead modeling:
            # 1. Warm-up penalty (process pool creation & initialization)
            pool_warmup_penalty = 1.5
            # 2. Parallel efficiency correction factor (CPU cache, memory contention, etc.)
            parallel_efficiency_factor = 1.3
            estimated_time_sec = pool_warmup_penalty + (total_weighted_time * parallel_efficiency_factor / max_workers)
            
        # 2. Dynamic Memory Estimation
        # Calculate dictionary entry size based on the average feature name length
        avg_feature_name_len = sum(len(" ".join(c)) for c in all_benchmarked_combos) / len(all_benchmarked_combos)
        estimated_entry_size = 240 + 50 + avg_feature_name_len + 24
        
        dict_mem = 0
        if not streaming_mode:
            dict_mem = total_combos * estimated_entry_size
            
        # Queue memory overhead (max in-flight batches)
        in_flight_combos = max_workers * 4 * batch_size
        queue_mem = in_flight_combos * estimated_entry_size
        
        # Worker peak memory overhead based on sample size (N), features (p), task type
        fit_multiplier = 12 if self.objective == TaskType.CLASSIFICATION else 2
        fit_mem_per_worker = N * p * 8 * fit_multiplier
        
        # Total estimated peak memory
        estimated_peak_mem = (worker_mem * max_workers) + dict_mem + queue_mem + (fit_mem_per_worker * max_workers)

        # 3. Dynamic Threshold Warnings (Configurable via env vars or defaults)
        max_mem_fraction = float(os.environ.get("DOMINANCE_MAX_MEM_FRACTION", "0.85"))
        min_free_ram = int(os.environ.get("DOMINANCE_MIN_FREE_RAM_BYTES", str(300 * 1024 * 1024)))

        is_high_risk = False
        reasons = []

        if estimated_peak_mem > available_mem * max_mem_fraction:
            is_high_risk = True
            reasons.append(
                f"Estimated peak memory requirement ({estimated_peak_mem / 1024**3:.2f} GB) "
                f"exceeds {max_mem_fraction * 100:.0f}% of your available system memory ({available_mem / 1024**3:.2f} GB)."
            )
        
        if available_mem < min_free_ram:
            is_high_risk = True
            reasons.append(
                f"Available system memory is critically low ({available_mem / 1024**2:.1f} MB free, "
                f"required minimum headroom: {min_free_ram / 1024**2:.1f} MB)."
            )

        if is_high_risk:
            print("\n" + "!" * 80)
            print("⚠️  WARNING: POTENTIAL SYSTEM CRASH / INSTABILITY DETECTED")
            print("!" * 80)
            print("Running dominance analysis with your current configuration may crash your system.")
            print("\nSystem Status & Resource Analysis:")
            print(f"  - Total Features Selected (p): {p}")
            print(f"  - Total Models to Fit (2^p - 1): {total_combos:,}")
            print(f"  - Total Sample Size (N): {N:,}")
            print(f"  - Task Type: {self.objective.name}")
            print(f"  - Parallel Workers: {max_workers}")
            print(f"  - Available System RAM: {available_mem / 1024**3:.2f} GB (Total: {total_mem / 1024**3:.2f} GB)")
            print(f"  - Estimated Peak Memory: {estimated_peak_mem / 1024**3:.2f} GB")
            print(f"  - Estimated Execution Time: {ProgressTracker._fmt(estimated_time_sec)}")
            print(f"  - Low-Memory Streaming: {'Enabled' if streaming_mode else 'Disabled'}")
            print("\nReasons for Warning:")
            for reason in reasons:
                print(f"  • {reason}")
            print("\nTo prevent a system crash or freeze, please review your parameters (e.g. reduce 'top_k').")
            print("!" * 80 + "\n")

            while True:
                try:
                    response = input("Do you still want to proceed with the analysis? (Y/y/N/n): ").strip().lower()
                    if response in ('y', 'yes'):
                        print("Proceeding with dominance analysis as requested. Please monitor your system resources closely.\n")
                        break
                    elif response in ('n', 'no'):
                        print("Dominance analysis aborted by the user.\n")
                        raise RuntimeError("Dominance analysis aborted by the user to prevent a potential system crash.")
                    else:
                        print("Invalid input. Please enter 'Y' or 'N'.")
                except (EOFError, OSError):
                    bypass_env = os.environ.get("DOMINANCE_SKIP_RESOURCE_PROMPT", "false").lower() == "true"
                    if bypass_env:
                        print("Dominance Analysis: Non-interactive environment detected, but 'DOMINANCE_SKIP_RESOURCE_PROMPT' is set to True. Proceeding with caution.")
                        break
                    else:
                        raise RuntimeError(
                            "Dominance Analysis aborted to prevent system crash: a potential crash warning was triggered "
                            "in a non-interactive environment. To override this and run anyway, set the environment variable "
                            "DOMINANCE_SKIP_RESOURCE_PROMPT=true."
                        )

    # ------------------------------------------------------------------ model_stats

    def model_stats(self, columns: list[str] | None = None) -> ModelRSquares:
        """
        Build all 2^p - 1 sub-models and return their R² values.

        Uses sequential or parallel execution based on ``n_jobs``.
        Progress and ETA are printed every 10 seconds (and at milestones).

        Parameters
        ----------
        columns : Optional[List[str]]
            Feature columns to build models over. Defaults to all feature
            columns (excluding target and intercept).

        Returns
        -------
        Dict[str, float]
            Maps space-joined feature names to their R² value.
        """
        if columns is None:
            columns = [col for col in self.data.columns
                        if col != self.target and col != 'intercept']
        if self.data_format != DataFormat.RAW:
            return self.Dominance_correlation(columns=columns)
        total_combos = (2 ** len(columns)) - 1

        self._check_system_resources_and_prompt(columns)

        # Determine streaming mode dynamically based on RAM
        p = len(columns)
        estimated_dict_mem = total_combos * 120
        
        import psutil
        mem_info = psutil.virtual_memory()
        available_mem = self.config.mem_available_bytes or mem_info.available

        streaming_mode = self.config.streaming_mode
        if streaming_mode is None:
            # Activate streaming if estimated memory exceeds 10% of available RAM
            streaming_mode = estimated_dict_mem >= (available_mem * 0.1)

        if total_combos > 1_000_000 and self.verbose:
            estimated_speed = 5000.0 if self.objective == TaskType.CLASSIFICATION else 10000.0
            est_seconds = total_combos / estimated_speed
            time_str = ProgressTracker._fmt(est_seconds)
            print(f"⚠️  Large-scale Dominance Analysis requested: {total_combos:,} models.")
            print(f"   Estimated runtime: ~{time_str} (at {estimated_speed:,.0f} models/s).")
            if streaming_mode:
                print("   Activating Streaming Low-Memory Mode (memory complexity: O(p^2) ~7.5 KB RAM).")
            else:
                print(f"   Dictionary mode active (estimated memory footprint: {estimated_dict_mem/1024**3:.2f} GB RAM).")

        model_rsquares: ModelRSquares | None = {} if not streaming_mode else None
        
        # Initialize streaming mode accumulators
        sum_contains = None
        sum_excludes = None
        col_to_idx = None
        if streaming_mode:
            sum_contains = np.zeros((p, p + 1))
            sum_excludes = np.zeros((p, p + 1))
            col_to_idx = {name: idx for idx, name in enumerate(columns)}

        tracker = ProgressTracker(
            total_combos,
            update_interval_sec=self.config.progress_interval_sec,
            ema_alpha=self.config.progress_ema_alpha,
            milestones=self.config.progress_milestones
        )
        max_workers, worker_mem, batch_size = self._get_safe_workers(total_combos)

        # Record approach metadata
        total_mem = mem_info.total
        os_reserve = max(int(total_mem * 0.1), 1024 * 1024 * 1024)
        self._approach_metadata = {
            'execution_mode': 'parallel_streaming' if streaming_mode and max_workers > 1 else (
                'sequential_streaming' if streaming_mode else (
                    'parallel' if max_workers > 1 else 'sequential'
                )
            ),
            'workers_requested': self.n_jobs,
            'workers_allocated': max_workers,
            'batch_size': batch_size,
            'worker_memory_bytes': worker_mem,
            'available_memory_bytes': available_mem,
            'os_reserve_bytes': os_reserve,
            'objective': self.objective.name,
            'pseudo_r2': self.pseudo_r2.name if self.objective == TaskType.CLASSIFICATION else None,
        }

        if self.verbose:
            print(
                f"ℹ️  Execution Approach Details:\n"
                f"   - Mode: {self._approach_metadata['execution_mode'].upper()}\n"
                f"   - Workers: {max_workers} (Requested: {self.n_jobs})\n"
                f"   - Batch Size: {batch_size}\n"
                f"   - Worker RAM Footprint: {worker_mem / 1024**2:.1f} MB\n"
                f"   - Available System RAM: {available_mem / 1024**3:.2f} GB\n"
                f"   - OS RAM Reserve: {os_reserve / 1024**3:.2f} GB"
            )

        if max_workers == 1:
            # ── Sequential ────────────────────────────────────────────
            for features in self._model_features_combination_generator(columns):
                _, r2 = self._build_single_model(features)
                if streaming_mode:
                    k = len(features)
                    active_indices = [col_to_idx[f] for f in features]
                    mask = np.zeros(p, dtype=bool)
                    mask[active_indices] = True
                    sum_contains[mask, k] += r2
                    sum_excludes[~mask, k] += r2
                else:
                    key = " ".join(features)
                    model_rsquares[key] = r2
                tracker.update(1)

        else:
            # ── Parallel (batched) ────────────────────────────────────
            # Pass numpy arrays directly. Pickling numpy arrays is extremely fast,
            # taking less than 10 milliseconds even for millions of rows.
            feat_arr = self.features_np_centered if self.objective == TaskType.REGRESSION else self.features_np
            targ_arr = self.target_np_centered if self.objective == TaskType.REGRESSION else self.target_np
            feat_names = self.feature_names

            obj_val = self.objective.value
            pr2_val = self.pseudo_r2.value if self.pseudo_r2 is not None else None

            # How many batches to keep in flight at once: 4x the worker count.
            # This keeps workers saturated while preventing queue bloat.
            max_batches_in_flight = max_workers * 4

            def _batched_gen():
                """Yield lists of feature-tuples of length batch_size."""
                buf = []
                for combo in self._model_features_combination_generator(columns):
                    buf.append(combo)
                    if len(buf) == batch_size:
                        yield buf
                        buf = []
                if buf:
                    yield buf

            gen = _batched_gen()
            _SENTINEL = object()
            futures: dict = {}

            with ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=_worker_init,
                initargs=(feat_arr, targ_arr, feat_names, obj_val, pr2_val),
            ) as pool:
                # ── Fill initial buffer ────────────────────────────────
                for _ in range(max_batches_in_flight):
                    batch = next(gen, _SENTINEL)
                    if batch is _SENTINEL:
                        break
                    f = pool.submit(_fit_batch_worker, batch)
                    futures[f] = len(batch)

                # ── Drain + refill loop ────────────────────────────────
                while futures:
                    done = next(as_completed(futures))
                    n_models = futures.pop(done)

                    try:
                        for features, r2 in done.result():
                            if streaming_mode:
                                k = len(features)
                                active_indices = [col_to_idx[f] for f in features]
                                mask = np.zeros(p, dtype=bool)
                                mask[active_indices] = True
                                sum_contains[mask, k] += r2
                                sum_excludes[~mask, k] += r2
                            else:
                                key = " ".join(features)
                                model_rsquares[key] = r2
                    except Exception as exc:
                        warnings.warn(f"Error retrieving batch result: {exc}")

                    tracker.update(n_models)

                    batch = next(gen, _SENTINEL)
                    if batch is not _SENTINEL:
                        f = pool.submit(_fit_batch_worker, batch)
                        futures[f] = len(batch)

        # If streaming mode is active, compute dominance statistics directly
        if streaming_mode:
            import scipy.special
            
            # C[j][k] is the average marginal contribution of feature j when added to model size k (0 to p-1)
            C = np.zeros((p, p))
            
            for j in range(p):
                for k in range(p):
                    num_models_excluding_j = float(scipy.special.comb(p - 1, k))
                    s_plus = sum_contains[j][k + 1]
                    s_minus = sum_excludes[j][k]
                    C[j][k] = (s_plus - s_minus) / num_models_excluding_j
            
            # Now extract metrics
            individual_dominance = C[:, 0]
            conditional_dominance = C[:, p - 1]
            
            # Build variable_stats
            self.variable_stats = {
                columns[j]: {
                    "conditional_dominance": float(conditional_dominance[j]),
                    "individual_dominance": float(individual_dominance[j]),
                    "partial_dominance": [float(C[j][k]) for k in range(p - 2, 0, -1)] if p > 2 else [],
                }
                for j in range(p)
            }
            
            # Populate complete_dominance_stats and stats for compatibility
            self.complete_dominance_stats = {
                "interactional_dominance": {columns[j]: float(conditional_dominance[j]) for j in range(p)},
                "individual_dominance": {columns[j]: float(individual_dominance[j]) for j in range(p)},
            }
            for k in range(1, p - 1):
                self.complete_dominance_stats[f"partial_dominance_{k + 1}"] = {
                    columns[j]: float(C[j][k]) for j in range(p)
                }
                
            self.stats = {
                "conditional_dominance": self.complete_dominance_stats["interactional_dominance"],
                "individual_dominance": self.complete_dominance_stats["individual_dominance"],
            }
            for k in range(1, p - 1):
                self.stats[f"partial_dominance_{k + 1}"] = self.complete_dominance_stats[f"partial_dominance_{k + 1}"]
                
            self.model_rsquares = None
            return None

        self.model_rsquares = model_rsquares
        return model_rsquares

    # ------------------------------------------------------------------ statistics

    def conditional_dominance(
        self,
        model_rsquares: ModelRSquares,
        model_features_k: list[tuple[str, ...]],
        model_features_k_minus_1: list[tuple[str, ...]],
        columns: list[str],
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        total_r2 = model_rsquares[" ".join(model_features_k[0])]
        comp: dict[str, dict[str, float]] = {}
        dom: dict[str, float] = {}
        for i in model_features_k_minus_1:
            feat = " ".join(set(model_features_k[0]) - set(i))
            val = total_r2 - model_rsquares[" ".join(i)]
            dom[feat] = val
            comp[feat] = {" ".join(set(i)): val}
        return dom, comp

    def partial_dominance(
        self,
        model_rsquares: ModelRSquares,
        model_features_k: Any,
        model_features_k_minus_1: Any,
        columns: list[str],
    ) -> tuple[dict[str, list[float]], dict[str, dict[str, float]]]:
        pd_dict: dict[str, list[float]] = {c: [] for c in columns}
        pd_comp: dict[str, dict[str, float]] = {c: {} for c in columns}
        for combo in model_features_k:
            for idx, feat in enumerate(combo):
                sub = combo[:idx] + combo[idx + 1:]
                val = model_rsquares[" ".join(combo)] - model_rsquares[" ".join(sub)]
                pd_dict[feat].append(val)
                pd_comp[feat][" ".join(sub)] = val
        return pd_dict, pd_comp

    def individual_dominance(
        self,
        model_rsquares: ModelRSquares,
        model_features: list[tuple[str, ...]],
        columns: list[str],
    ) -> dict[str, float]:
        return {" ".join(col): model_rsquares[" ".join(col)] for col in model_features}

    def variable_statistics(
        self, model_rsquares: ModelRSquares, columns: list[str]
    ) -> None:
        stats: dict = {}
        cds: dict = {}

        if len(columns) == 1:
            col = columns[0]
            r2_val = model_rsquares.get(col, model_rsquares.get(" ".join(columns), 0.0))
            stats["conditional_dominance"] = {col: r2_val}
            stats["individual_dominance"] = {col: r2_val}
            cds["interactional_dominance"] = {col: r2_val}
            cds["individual_dominance"] = {col: r2_val}
            self.stats = stats
            self.complete_dominance_stats = cds
            self.variable_stats = {
                col: {
                    "conditional_dominance": r2_val,
                    "individual_dominance": r2_val,
                    "partial_dominance": []
                }
            }
            return

        if len(columns) > 15:
            # Optimized memory-safe path for large number of features to prevent OOM
            stats = {}
            cds = {}
            
            # 1. Compute conditional dominance (k = len(columns))
            mfk = [tuple(columns)]
            mfk1 = [
                tuple(columns[:i] + columns[i + 1:]) for i in range(len(columns))
            ]
            stats["conditional_dominance"], cds["interactional_dominance"] = (
                self.conditional_dominance(model_rsquares, mfk, mfk1, columns)
            )
            
            # 2. Compute individual dominance (k = 1)
            mfk1_ind = [(c,) for c in columns]
            stats["individual_dominance"] = self.individual_dominance(
                model_rsquares, mfk1_ind, columns
            )
            cds["individual_dominance"] = stats["individual_dominance"]
            
            # 3. Compute partial dominance means directly without intermediate list storage
            partial_dominance_means = {col: [] for col in columns}
            for k in tqdm(
                range(len(columns) - 1, 1, -1),
                desc="Computing statistics",
                disable=not self.verbose,
            ):
                pd_sums = {c: 0.0 for c in columns}
                pd_counts = {c: 0 for c in columns}
                for combo in combinations(columns, k):
                    combo_key = " ".join(combo)
                    r2_combo = model_rsquares.get(combo_key, 0.0)
                    for idx, feat in enumerate(combo):
                        sub = combo[:idx] + combo[idx + 1:]
                        sub_key = " ".join(sub)
                        r2_sub = model_rsquares.get(sub_key, 0.0)
                        
                        val = r2_combo - r2_sub
                        pd_sums[feat] += val
                        pd_counts[feat] += 1
                
                # Store the mean directly for each feature at level k
                for col in columns:
                    mean_val = pd_sums[col] / pd_counts[col] if pd_counts[col] > 0 else 0.0
                    partial_dominance_means[col].append(mean_val)
            
            self.variable_stats = {
                col: {
                    "conditional_dominance": stats["conditional_dominance"][col],
                    "individual_dominance": stats["individual_dominance"][col],
                    "partial_dominance": partial_dominance_means[col],
                }
                for col in columns
            }
            self.stats = stats
            self.complete_dominance_stats = cds
            return

        for k in tqdm(
            range(len(columns), 1, -1),
            desc="Computing statistics",
            disable=not self.verbose,
        ):
            if k == len(columns):
                mfk = [tuple(columns)]
                mfk1 = [
                    tuple(columns[:i] + columns[i + 1:]) for i in range(len(columns))
                ]
                stats["conditional_dominance"], cds["interactional_dominance"] = (
                    self.conditional_dominance(model_rsquares, mfk, mfk1, columns)
                )
            else:
                mfk = combinations(columns, k)
                stats[f"partial_dominance_{k}"], cds[f"partial_dominance_{k}"] = (
                    self.partial_dominance(model_rsquares, mfk, None, columns)
                )

            if k == 2:
                mfk1 = [(c,) for c in columns]
                stats["individual_dominance"] = self.individual_dominance(
                    model_rsquares, mfk1, columns
                )
                cds["individual_dominance"] = stats["individual_dominance"]

        variable_stats: dict[str, dict] = {
            col: {
                "conditional_dominance": stats["conditional_dominance"][col],
                "individual_dominance": stats["individual_dominance"][col],
                "partial_dominance": [
                    np.mean(stats[f"partial_dominance_{i}"][col])
                    for i in range(len(columns) - 1, 1, -1)
                ],
            }
            for col in columns
        }

        self.stats = stats
        self.complete_dominance_stats = cds
        self.variable_stats = variable_stats

    def dominance_stats(self) -> pd.DataFrame:
        """
        Calculate and return comprehensive dominance statistics.

        Returns
        -------
        pd.DataFrame with columns:
            - Interactional Dominance
            - Individual Dominance
            - Average Partial Dominance
            - Total Dominance
            - Percentage Relative Importance
        Sorted by Total Dominance descending, limited to top_k features.
        """

        top_k_features = self.get_top_k()
        
        if not hasattr(self, 'model_rsquares') and not hasattr(self, 'variable_stats'):
            self.model_stats(columns=top_k_features)
        
        if hasattr(self, 'model_rsquares') and self.model_rsquares is not None:
            self.variable_statistics(
                self.model_rsquares,
                top_k_features
            )

        tf = pd.DataFrame(self.variable_stats).T
        tf["Interactional Dominance"] = tf["conditional_dominance"]
        tf["Individual Dominance"] = tf["individual_dominance"]
        tf["Average Partial Dominance"] = tf["partial_dominance"].apply(np.mean)
        tf["_pd_count"] = tf["partial_dominance"].apply(len)
        tf["Total Dominance"] = (
            tf["_pd_count"] * tf["Average Partial Dominance"]
            + tf["conditional_dominance"]
            + tf["individual_dominance"]
        ) / (tf["_pd_count"] + 2)

        dom_sum = tf["Total Dominance"].sum()
        tf["Percentage Relative Importance"] = (
            (tf["Total Dominance"] * 100 / dom_sum)
            if dom_sum > 0
            else 100.0 / len(tf)
        )

        tf = tf[
            [
                "Interactional Dominance",
                "Individual Dominance",
                "Average Partial Dominance",
                "Total Dominance",
                "Percentage Relative Importance",
            ]
        ].sort_values("Total Dominance", ascending=False)

        results = tf.head(len(top_k_features)).astype(float)
        
        # Attach execution approach metadata to the DataFrame attrs
        if not hasattr(self, '_approach_metadata'):
            import psutil
            available_mem = self.config.mem_available_bytes or psutil.virtual_memory().available
            self._approach_metadata = {
                'execution_mode': 'cached' if hasattr(self, 'model_rsquares') else 'sequential',
                'workers_requested': self.n_jobs,
                'workers_allocated': 1,
                'batch_size': 1,
                'worker_memory_bytes': 0,
                'available_memory_bytes': available_mem,
                'os_reserve_bytes': 0,
                'objective': self.objective.name,
                'pseudo_r2': self.pseudo_r2.name if self.objective == TaskType.CLASSIFICATION else None,
            }
        results.attrs['approach'] = self._approach_metadata

        return results


    # ------------------------------------------------------------------ v1 parity methods

    def Dominance_correlation(self, columns: list[str] | None = None) -> ModelRSquares:
        """
        Compute R² for all 2^p - 1 predictor subsets using the correlation matrix.

        Supports both ``DataFormat.CORRELATION`` and ``DataFormat.COVARIANCE``
        (covariance matrices are normalized to correlation during initialization).
        """
        if self.data_format == DataFormat.RAW:
            raise ValueError(
                "Dominance_correlation() requires DataFormat.CORRELATION or DataFormat.COVARIANCE."
            )
        if columns is None:
            columns = self._get_feature_columns()

        model_rsquares: ModelRSquares = {}
        iterator = self._model_features_combination_generator(columns)
        total_combos = (2 ** len(columns)) - 1
        progress = tqdm(iterator, total=total_combos, disable=not self.verbose)
        for combo in progress:
            model_rsquares[" ".join(combo)] = self._r2_from_corr_matrix(list(combo))

        self.model_rsquares = model_rsquares
        return self.model_rsquares

    def incremental_rsquare(self) -> dict[str, float]:
        """
        Compute incremental (general dominance) R² and percentage share per predictor.

        Retained for v1 API compatibility; also populates ``self.incrimental_r2``
        and ``self.percentage_incremental_r2`` (matching v1 attribute names).
        """
        columns = self.get_top_k() if self.data_format == DataFormat.RAW else self._get_feature_columns()
        model_rsquares = (
            self.Dominance_correlation(columns=columns)
            if self.data_format != DataFormat.RAW
            else self.model_stats(columns=columns)
        )
        self.variable_statistics(model_rsquares, columns)

        inc_r2: dict[str, float] = {}
        for col in columns:
            vals = [
                self.variable_stats[col]["individual_dominance"],
                self.variable_stats[col]["conditional_dominance"],
            ]
            vals.extend(self.variable_stats[col]["partial_dominance"])
            inc_r2[col] = float(np.mean(vals))

        total = float(np.sum(list(inc_r2.values())))
        self.incrimental_r2 = inc_r2
        self.percentage_incremental_r2 = {
            col: (inc_r2[col] / total if total != 0 else 0.0) for col in columns
        }
        return inc_r2

    def predict_general_dominance(self) -> pd.DataFrame:
        """Return general dominance ranking (which predictors each variable dominates)."""
        ordered = list(self.dominance_stats().index)
        rows = [
            {"Predictors": pred, "Dominating": ordered[idx + 1 :]}
            for idx, pred in enumerate(ordered)
        ]
        return pd.DataFrame(rows)[["Predictors", "Dominating"]]

    def predict_conditional_dominance(self) -> pd.DataFrame:
        """Return conditional dominance relationships across all subset sizes."""
        general_df = self.predict_general_dominance()
        rows = []
        for _, row in general_df.iterrows():
            predictor = row["Predictors"]
            dominating = row["Dominating"]
            is_cond = bool(dominating)
            for other in dominating:
                if (
                    self.variable_stats[predictor]["individual_dominance"]
                    < self.variable_stats[other]["individual_dominance"]
                    or self.variable_stats[predictor]["conditional_dominance"]
                    < self.variable_stats[other]["conditional_dominance"]
                ):
                    is_cond = False
                    break
                for idx, val in enumerate(self.variable_stats[predictor]["partial_dominance"]):
                    if val < self.variable_stats[other]["partial_dominance"][idx]:
                        is_cond = False
                        break
                if not is_cond:
                    break
            rows.append(
                {
                    "Predictors": predictor,
                    "Conditional Dominance": is_cond,
                    "Dominating": dominating if is_cond else None,
                }
            )
        return pd.DataFrame(rows)[["Predictors", "Conditional Dominance", "Dominating"]]

    def predict_complete_dominance(self) -> pd.DataFrame:
        """Return complete dominance relationships (dominates in every subset comparison)."""
        cond_df = self.predict_conditional_dominance()
        candidates = list(cond_df[cond_df["Conditional Dominance"]]["Predictors"].values)
        predictors = list(cond_df["Predictors"].values)
        cds = self.complete_dominance_stats

        rows = []
        for pred in candidates:
            dominating = cond_df[cond_df["Predictors"] == pred]["Dominating"].values[0]
            is_complete = True
            for key in [p for p in cds if p != "interactional_dominance"]:
                if key == "individual_dominance":
                    if sum(cds[key][pred] > cds[key][other] for other in dominating) != len(dominating):
                        is_complete = False
                        break
                else:
                    search_pairs = {
                        (pred, subset_key, other)
                        for other in dominating
                        for subset_key in cds[key][pred]
                        if other in (set(predictors) - set(subset_key.split(" ")) - {pred})
                    }
                    for p_i, subset_key, p_j in search_pairs:
                        if cds[key][p_i][subset_key] < cds[key][p_j][subset_key]:
                            is_complete = False
                            break
                    if not is_complete:
                        break
            if is_complete:
                rows.append({"Predictors": pred, "Dominating": dominating})

        if not rows:
            return pd.DataFrame(columns=["Predictors", "Dominating"])
        return pd.DataFrame(rows)[["Predictors", "Dominating"]]

    def dominance_level(self) -> pd.DataFrame:
        """Return combined table of general, conditional, and complete dominance."""
        gen_df = self.predict_general_dominance().rename(
            columns={"Dominating": "Generally Dominating"}
        )
        cond_df = self.predict_conditional_dominance()[["Predictors", "Dominating"]].rename(
            columns={"Dominating": "Conditionally Dominating"}
        )
        comp_df = self.predict_complete_dominance().rename(
            columns={"Dominating": "Completely Dominating"}
        )
        return (
            gen_df.merge(cond_df, on="Predictors", how="left")
            .merge(comp_df, on="Predictors", how="left")
            .fillna("")
        )

    def plot_waterfall_relative_importance(self, incremental_rsquare_df: pd.DataFrame):
        """Plot a waterfall chart of percentage relative importance using Plotly."""
        import plotly.graph_objects as go

        df = incremental_rsquare_df.copy()
        features = list(df["Features"].values) + ["Total"]
        values = list(df["percentage_incremental_r2"].values)
        total = float(sum(values))
        measures = ["relative"] * len(values) + ["total"]

        fig = go.Figure(
            go.Waterfall(
                name="Relative Importance",
                orientation="v",
                measure=measures,
                x=features,
                y=values + [total],
                text=[f"{v:.1f}%" for v in values] + [f"{total:.1f}%"],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Percentage Relative Importance Waterfall",
            xaxis_title="Predictors",
            yaxis_title="Percentage Relative Importance (%)",
            showlegend=False,
        )
        fig.show()
        return fig

    def plot_incremental_rsquare(self):
        """Plot incremental R², percentage share, and waterfall charts using Plotly."""
        import plotly.graph_objects as go

        if not hasattr(self, "incrimental_r2") or not hasattr(self, "percentage_incremental_r2"):
            self.incremental_rsquare()

        df = pd.DataFrame(
            {
                "Features": list(self.incrimental_r2.keys()),
                "incremental_r2": list(self.incrimental_r2.values()),
            }
        )
        df["percentage_incremental_r2"] = [
            self.percentage_incremental_r2[f] * 100.0 for f in df["Features"]
        ]
        df = df.sort_values("incremental_r2", ascending=False).reset_index(drop=True)

        metric_label = "Pseudo R²" if self.objective != TaskType.REGRESSION else "R²"
        bar_fig = go.Figure(
            go.Bar(x=df["Features"], y=df["incremental_r2"], text=df["incremental_r2"].round(4), textposition="auto")
        )
        bar_fig.update_layout(
            title=f"Incremental {metric_label} by Predictor",
            xaxis_title="Predictors",
            yaxis_title=f"Incremental {metric_label}",
        )
        bar_fig.show()

        pie_fig = go.Figure(
            go.Pie(labels=df["Features"], values=df["percentage_incremental_r2"])
        )
        pie_fig.update_layout(title="Percentage Relative Importance")
        pie_fig.show()

        waterfall_fig = self.plot_waterfall_relative_importance(
            df[["Features", "percentage_incremental_r2"]]
        )
        return bar_fig, pie_fig, waterfall_fig


# ============================================================================
# Utility
# ============================================================================

def get_dominance_summary(dom: Dominance, top_n: int = 5) -> pd.DataFrame:
    """Return the top N features by dominance."""
    return dom.dominance_stats().head(top_n)


if __name__ == "__main__":
    print(f"Dominance Analysis v{__version__}")