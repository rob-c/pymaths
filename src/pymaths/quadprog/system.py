"""Newton's equations for a step, brought down to one symmetric system and solved."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contraction import fmuladd
from ..linalg import Factors, Singular, decompose_lu_by_size, solve_lu
from .point import Pair, Point
from .problem import Problem
from .residual import Residual

__all__ = ["System"]

#: The size below which a pivot counts as nought.
TOLERANCE = float(np.finfo(np.float64).eps)


class System:
    """The equations for one problem: the slacks and prices are put in terms of ``x`` and the
    rows' values, whose own coefficients are all that changes from point to point.

    Near the end of a search that cannot succeed the system may have no solution, to a
    double's precision. Its right-hand side is then taken for one, which is a step in some
    direction: the search finds by itself that it is getting nowhere, and says so.
    """

    def __init__(self, problem: Problem) -> None:
        unknowns, equations, rows = self.shape = problem.shape
        self.matrix = np.zeros((sum(self.shape),) * 2)
        self.matrix[:unknowns, :unknowns] = problem.curvature
        for block, start in ((problem.equal, unknowns), (problem.rows, unknowns + equations)):
            self.matrix[start : start + len(block), :unknowns] = block
            self.matrix[:unknowns, start : start + len(block)] = block.T
        self._diagonal = problem.curvature.diagonal()
        self._inverse = np.zeros(rows)
        self._factors: Factors | None = None

    def factor(self, at: Point) -> None:
        """Make the system that of ``at``."""
        unknowns, equations, _rows = self.shape
        diagonal, weight = self._diagonal.copy(), np.zeros(self.shape[2])
        for pair in at.pairs:
            added = diagonal if pair.of == "x" else weight
            added[pair.there] += pair.price[pair.there] / pair.slack[pair.there]
        if np.any(weight == 0.0):
            raise ValueError("a row with no bound at all constrains nothing: leave it out")
        self._inverse = -1.0 / weight
        places = np.arange(sum(self.shape))
        self.matrix[places[:unknowns], places[:unknowns]] = diagonal
        last = places[unknowns + equations :]
        self.matrix[last, last] = self._inverse
        self._factors = _decomposed(self.matrix)

    def solve(self, at: Point, left: Residual, step: Point) -> None:
        """Into ``step``, what would take ``left`` up: a step to be taken the other way."""
        totals = {"x": left.slope, "s": left.prices}
        for pair, slack, product in zip(at.pairs, left.slacks, left.products, strict=True):
            ratio = _over(pair.price, pair)
            partly = fmuladd(ratio, slack, totals[pair.of])
            totals[pair.of] = partly + pair.sign * _over(product, pair)
        self._solve_rest(step, totals["x"], left, totals["s"])
        for pair, ahead, slack, product in zip(
            at.pairs, step.pairs, left.slacks, left.products, strict=True
        ):
            change = pair.sign * (getattr(step, pair.of) - slack)
            ahead.slack = np.where(pair.there, change, 0.0)
            ahead.price = _over(fmuladd(-pair.price, ahead.slack, product), pair)

    def _solve_rest(self, step: Point, slope: Any, left: Residual, weighed: Any) -> None:
        unknowns, equations, _rows = self.shape
        rows = fmuladd(-self._inverse, weighed, left.rows)
        found = np.concatenate((slope, left.equal, rows))
        if self._factors is not None:
            found = solve_lu(self._factors, found)
        step.x = found[:unknowns]
        step.y = -found[unknowns : unknowns + equations]
        step.z = -found[unknowns + equations :]
        step.s = -((weighed - step.z) * self._inverse)


def _decomposed(matrix: Any) -> Factors | None:
    """``matrix`` decomposed, or ``None`` if that is no use for solving anything."""
    try:
        factors = decompose_lu_by_size(matrix, TOLERANCE)
    except Singular:
        return None
    return factors if np.abs(factors.lu.diagonal()).min() >= TOLERANCE else None


def _over(values: Any, pair: Pair) -> Any:
    """``values`` over the slacks, where there are any."""
    return np.divide(values, pair.slack, out=np.zeros(len(values)), where=pair.there)
