"""The programme to be solved: its cost, its equations, its inequalities and its bounds."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contraction import fmuladd
from ..linalg import multiply
from ..linalg.loops import accumulate_in_eights

__all__ = ["Bounds", "Problem", "largest"]


def largest(values: Any) -> float:
    """The largest size among ``values``, and nought for none."""
    return float(np.abs(values).max(initial=0.0))


class Bounds:
    """What some quantities may not go below or above, and which of those bounds are there.

    ``has_low`` and ``has_high`` are nought where there is no bound, and the bound itself must
    be nought there too: one given and not asked for is taken for a mistake.
    """

    def __init__(self, low: Any, has_low: Any, high: Any, has_high: Any) -> None:
        self.low, self.has_low, self.high, self.has_high = (
            np.asarray(values, dtype=np.float64) for values in (low, has_low, high, has_high)
        )
        for bound, there in ((self.low, self.has_low), (self.high, self.has_high)):
            if bound.shape != there.shape or bound.shape != self.low.shape:
                raise ValueError("a bound and what says whether it is there are of one length")
            if np.any((there == 0.0) & (bound != 0.0)):
                raise ValueError("a bound that is not there must be given as nought")

    @classmethod
    def above(cls, low: Any) -> Bounds:
        """Bounded from below alone."""
        low = np.asarray(low, dtype=np.float64)
        return cls(low, np.ones(low.shape), np.zeros(low.shape), np.zeros(low.shape))

    @classmethod
    def none(cls, count: int) -> Bounds:
        """``count`` quantities that may be anything."""
        return cls(*np.zeros((4, count)))


class Problem:
    """``c.x + x.Q.x / 2`` to be made least, and what ``x`` has to keep to.

    ``equal`` is ``(A, b)`` for ``A x = b``, and ``between`` ``(C, bounds)`` for rows of ``C x``
    that stay within bounds; either is left out where there is none.
    """

    def __init__(
        self, cost: Any, curvature: Any, bounds: Bounds, equal: tuple[Any, Any] | None = None,
        between: tuple[Any, Bounds] | None = None,
    ) -> None:
        self.cost = np.asarray(cost, dtype=np.float64)
        self.curvature = np.asarray(curvature, dtype=np.float64)
        self.bounds = bounds
        count = len(self.cost)
        left, right = equal if equal is not None else (np.zeros((0, count)), np.zeros(0))
        self.equal = np.asarray(left, dtype=np.float64)
        self.target = np.asarray(right, dtype=np.float64)
        rows, self.row_bounds = between if between is not None else (
            np.zeros((0, count)), Bounds.none(0))
        self.rows = np.asarray(rows, dtype=np.float64)
        wanted = (
            (self.curvature, (count, count)), (bounds.low, (count,)),
            (self.equal, (len(self.target), count)),
            (self.rows, (len(self.row_bounds.low), count)),
        )  # fmt: skip
        if any(held.shape != shape for held, shape in wanted):
            raise ValueError(
                f"the matrices and bounds of a programme in {count} unknowns do not fit it and "
                f"one another: {[held.shape for held, _ in wanted]}"
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        """How many unknowns, equations and bounded rows there are."""
        return len(self.cost), len(self.target), len(self.rows)

    def size(self) -> float:
        """The largest number in the data, which residuals are measured against. The equations'
        and the rows' coefficients are left out, as they are in the code this follows."""
        within, across = self.bounds, self.row_bounds
        return max(largest(held) for held in (
            self.cost, self.curvature, self.target,
            within.low, within.high, across.low, across.high,
        ))  # fmt: skip

    def objective(self, x: Any) -> float:
        """What is being made least, at ``x``."""
        slope = fmuladd(0.5, multiply(self.curvature, x), self.cost)
        return accumulate_in_eights(0.0, slope, x)
