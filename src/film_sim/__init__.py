"""film-sim: first-principles 35 mm colour-negative film simulation.

The public surface is intentionally small.  A simulation is driven by
:class:`SimulationConfig`; the physical stages live in their own modules so
they can be inspected and tested independently.
"""

from ._version import __version__
from .config import (
    FilmFormat,
    FilmStock,
    SimulationConfig,
    SpectralConfig,
    apply_what_if,
)
from .simulate import SimulationResult, simulate
from .stocks import STOCKS, get_stock

__all__ = [
    "STOCKS",
    "FilmFormat",
    "FilmStock",
    "SimulationConfig",
    "SimulationResult",
    "SpectralConfig",
    "__version__",
    "apply_what_if",
    "get_stock",
    "simulate",
]
