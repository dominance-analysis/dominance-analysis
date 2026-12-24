Welcome to Dominance-Analysis Documentation!
############################################

|pypi package| |python| |license| |docs| |issues|

.. |pypi package| image:: https://img.shields.io/badge/pypi-2.0.0-blue.svg
    :alt: PyPI version
    :target: https://pypi.org/project/dominance-analysis/

.. |python| image:: https://img.shields.io/badge/python-3.9+-blue.svg
    :alt: Python version
    :target: https://www.python.org/downloads/

.. |license| image:: https://img.shields.io/github/license/dominance-analysis/dominance-analysis.svg
    :alt: MIT License
    :target: https://github.com/dominance-analysis/dominance-analysis/blob/master/LICENSE

.. |docs| image:: https://readthedocs.org/projects/dominance-analysis/badge/?version=latest
    :alt: Documentation Status
    :target: https://dominance-analysis.readthedocs.io/en/latest/

.. |issues| image:: https://img.shields.io/github/issues/dominance-analysis/dominance-analysis.svg
    :alt: GitHub Issues
    :target: https://github.com/dominance-analysis/dominance-analysis/issues

**Dominance-Analysis v2.0.0** is a Python library for determining the accurate and intuitive relative importance of predictors in regression and classification models using game-theoretic dominance analysis (Shapley Value Regression).

Version 2.0 introduces a parallelized core engine (``dominance_analysis.dominance_v2``), scikit-learn estimators, SHAP comparison utilities, a command-line interface, and a Streamlit dashboard — while keeping the legacy v1 module untouched at ``dominance_analysis.dominance`` for full backward compatibility.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   Introduction <Introduction>
   Dominance Statistics <Dominance-Statistics>
   Dominance Levels <Dominance-Levels>
   Installation and User Guide <Parameters>
   Migrating from v1 to v2 <Migration-v1-to-v2>
   Examples <https://github.com/dominance-analysis/dominance-analysis/tree/master/examples>

Compatibility
=============

- **Python**: 3.9, 3.10, 3.11, 3.12
- **Default API**: v2 (``from dominance_analysis import Dominance, TaskType, DataFormat, PseudoR2Type``)
- **Legacy v1 API**: untouched at ``from dominance_analysis.dominance import Dominance``

Authors & License
=================

Released under the open-source MIT License. Based on the methodology developed by Budescu (1993), Azen & Budescu (2003), and Azen & Traxel (2009).

Developed by `Shashank Shekhar`_, `Sajan Bhagat`_, `Kunjithapatham Sivakumar`_, and `Bala Koteshwar Kolluri`_.

Pull requests submitted to the `GitHub Repo`_ are welcome!

.. _Shashank Shekhar: https://github.com/quintshekhar
.. _Sajan Bhagat: https://github.com/bhagatsajan0073
.. _Kunjithapatham Sivakumar: https://github.com/Vibish
.. _Bala Koteshwar Kolluri: https://github.com/balakolluri
.. _GitHub Repo: https://github.com/dominance-analysis/dominance-analysis
