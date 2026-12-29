#!/usr/bin/env python
"""
Legacy setup.py wrapper for dominance-analysis.

Primary package configuration lives in pyproject.toml.
"""

from setuptools import find_packages, setup

if __name__ == "__main__":
    setup(
        packages=find_packages(include=["dominance_analysis", "dominance_analysis.*"]),
        include_package_data=True,
    )
