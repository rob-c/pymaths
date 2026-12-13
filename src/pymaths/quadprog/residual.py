"""What a point fails to satisfy, and by how much."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contraction import fmuladd
from ..linalg import multiply
from ..linalg.loops import accumulate_in_eights
from .point import Point
from .problem import Problem, largest

__all__ = ["Residual"]


class Residual:
    """The conditions of an optimum, each as what is left of it at a point.

    ``slope`` is the derivative by ``x``, ``equal`` the equations, ``rows`` the rows' values and
    ``prices`` their prices; ``slacks`` and ``products`` are, for each of the point's pairs, the
    bounds and the slack times price. ``size`` is the largest of all but the products, and
    ``gap`` the difference between the programme's value and its dual's.
    """

    def __init__(self, at: Point) -> None:
        """Nothing left of any condition, for points such as ``at``."""
        self.slope, self.equal = np.zeros(len(at.x)), np.zeros(len(at.y))
        self.rows, self.prices = np.zeros(len(at.z)), np.zeros(len(at.z))
        self.slacks = [np.zeros(len(pair.slack)) for pair in at.pairs]
        self.products = [np.zeros(len(pair.slack)) for pair in at.pairs]
        self.size = self.gap = 0.0

    def measure(self, problem: Problem, at: Point) -> None:
        """Everything but the products, at ``at``."""
        slope = problem.cost + multiply(problem.curvature, at.x)
        gap = accumulate_in_eights(0.0, slope, at.x)
        slope = slope - multiply(problem.equal.T, at.y) - multiply(problem.rows.T, at.z)
        self.equal = multiply(problem.equal, at.x) - problem.target
        gap -= accumulate_in_eights(0.0, problem.target, at.y)
        self.rows = multiply(problem.rows, at.x) - at.s
        prices = at.z.copy()
        for index, pair in enumerate(at.pairs):
            if pair.of == "x":
                slope = slope - pair.sign * pair.price
            else:
                prices = prices - pair.sign * pair.price
            value = np.where(pair.there, getattr(at, pair.of) - pair.bound, 0.0)
            self.slacks[index] = value - pair.sign * pair.slack
            gap -= pair.sign * accumulate_in_eights(0.0, pair.bound, pair.price)
        self.slope, self.prices, self.gap = slope, prices, gap
        self.size = max(map(largest, (slope, self.equal, self.rows, prices, *self.slacks)))

    def multiply_out(self, at: Point) -> None:
        """The products of ``at``'s slacks and prices."""
        self.products = [pair.slack * pair.price for pair in at.pairs]

    def add_products(self, step: Point, shift: float) -> None:
        """The products of ``step``'s added, and ``shift`` at every bound."""
        self.products = [
            fmuladd(pair.slack, pair.price, held) + shift * pair.there
            for held, pair in zip(self.products, step.pairs, strict=True)
        ]

    def project(self, at: Point, low: float, high: float) -> None:
        """Each product replaced by what would bring it between ``low`` and ``high``, and by no
        more than ``high`` downwards: Gondzio's correction."""
        self.products = [
            np.where(pair.there, _projected(held, low, high), 0.0)
            for held, pair in zip(self.products, at.pairs, strict=True)
        ]


def _projected(values: Any, low: float, high: float) -> Any:
    moved = np.where(values < low, low - values, np.where(values > high, high - values, 0.0))
    return np.maximum(moved, -high)
