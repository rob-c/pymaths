"""Pure-Python splines, smoothers (LOWESS, kernel, Friedman's SuperSmoother) and 2-D Delaunay.

NumPy-backed implementations of cubic and quintic splines (including weighted linear spline
fitting), R's ``approx``/``ksmooth``/``lowess`` and Friedman's ``supsmu``, and 2-D Delaunay
triangulation and piecewise-linear surface interpolation—with no SciPy or Fortran dependency.
"""

from __future__ import annotations

from .delaunay import Delaunay, TriangulationError, use_error_type
from .smooth import TIES, added, approx1, collapse_ties, ksmooth, lowess, spread
from .spline import (
    CUBIC,
    QUINTIC,
    CubicKnot,
    Knot,
    QuinticKnot,
    Spline,
    SplineFit,
    design_matrix,
    evenly_spread,
    fit_spline,
    knot_positions,
    save_text,
)
from .supsmu import SPANS, smooth, supsmu

__all__ = [
    "CUBIC",
    "QUINTIC",
    "SPANS",
    "TIES",
    "CubicKnot",
    "Delaunay",
    "Knot",
    "QuinticKnot",
    "Spline",
    "SplineFit",
    "TriangulationError",
    "added",
    "approx1",
    "collapse_ties",
    "design_matrix",
    "evenly_spread",
    "fit_spline",
    "knot_positions",
    "ksmooth",
    "lowess",
    "save_text",
    "smooth",
    "spread",
    "supsmu",
    "use_error_type",
]
