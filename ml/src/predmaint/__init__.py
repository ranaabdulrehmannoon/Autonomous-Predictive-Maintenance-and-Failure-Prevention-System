"""Machine-learning core of the predictive maintenance system.

This package is deliberately independent of the API and the frontend: it can
be installed and used on its own (notebooks, batch jobs, CI) and is consumed
by the backend as a library.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("predmaint")
except PackageNotFoundError:  # pragma: no cover - only when run from a bare checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
