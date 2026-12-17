"""REST API of the predictive maintenance system."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("predmaint-api")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
