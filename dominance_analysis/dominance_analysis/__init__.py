"""
Dominance Analysis Package

Determines the relative importance of predictors in regression and
classification models using dominance analysis.

- Default top-level API exports v2 (from ``dominance_analysis.dominance_v2``).
- Legacy v1 implementation remains untouched at ``dominance_analysis.dominance``.
"""

__version__ = "2.0.0"
__author__ = "Sajan Kumar Bhagat, Kunjithapatham Sivakumar, Shashank Shekhar, Bala Koteshwar Kolluri"
__license__ = "MIT"

from .dominance_v2 import (
    DataFormat,
    Dominance,
    DominanceConfig,
    DominanceStats,
    FeatureCombinations,
    ModelRSquares,
    PseudoR2Type,
    TaskType,
    get_dominance_summary,
    load_dotenv,
)


def test_package_function():
    """Legacy package smoke-test helper retained for v1 compatibility."""
    return "Dominance Analysis Package"


__all__ = [
    "DataFormat",
    "Dominance",
    "DominanceConfig",
    "DominanceStats",
    "FeatureCombinations",
    "ModelRSquares",
    "PseudoR2Type",
    "TaskType",
    "__author__",
    "__license__",
    "__version__",
    "get_dominance_summary",
    "load_dotenv",
    "test_package_function",
]
