"""Where a search for the solution stands: the unknowns, and a slack and a price for each bound.

An interior point keeps every slack - how far a quantity is from its bound - and every price -
what it would cost to lean on the bound - above nought, and drives the product of the two to
nought. The four kinds of bound go through the same arithmetic, so they are four :class:`Pair`
s, always in the same order: the rows' lower and upper bounds, then the unknowns' own.
"""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

import numpy as np

from ..contraction import fmuladd
from ..linalg.loops import accumulate_in_eights
from .problem import Bounds, Problem

__all__ = ["Blocking", "Pair", "Point"]

#: The kinds of bound, in the order every loop takes them: whose it is, and which side.
KINDS = (("s", "low"), ("s", "high"), ("x", "low"), ("x", "high"))


def axpy(total: Any, scale: float, added: Any) -> Any:
    """``total += scale * added`` as it is compiled: a plain sum or difference at one and minus
    one, and a product rounded together with its sum otherwise."""
    if scale in (1.0, -1.0):
        return total + scale * added
    return fmuladd(scale, added, total)


class Pair:
    """The slacks and the prices of one kind of bound, nought where there is no such bound."""

    __slots__ = ("of", "side", "bound", "there", "slack", "price")

    def __init__(self, of: str, side: str, bounds: Bounds) -> None:
        self.of, self.side = of, side
        self.bound = getattr(bounds, side)
        self.there = getattr(bounds, f"has_{side}") != 0.0
        self.slack = np.zeros(len(self.bound))
        self.price = np.zeros(len(self.bound))

    @property
    def sign(self) -> float:
        """One for a lower bound, whose slack grows with the quantity, and minus one above."""
        return 1.0 if self.side == "low" else -1.0

    def copied(self) -> Pair:
        made = copy.copy(self)
        made.slack, made.price = self.slack.copy(), self.price.copy()
        return made


class Blocking(NamedTuple):
    """The bound that stops a step: how far it lets the step go, whether it is a slack (1) or a
    price (2) that reaches nought first, and both with how they change. 0 is for no bound."""

    reach: float
    which: int = 0
    slack: float = 0.0
    slack_step: float = 0.0
    price: float = 0.0
    price_step: float = 0.0


class Point:
    """``x``, the prices ``y`` of the equations and ``z`` of the rows, the rows' values ``s``,
    and a :class:`Pair` for each kind of bound the problem has any of."""

    def __init__(self, problem: Problem) -> None:
        unknowns, equations, rows = problem.shape
        self.x, self.y = np.zeros(unknowns), np.zeros(equations)
        self.z, self.s = np.zeros(rows), np.zeros(rows)
        held = {"x": problem.bounds, "s": problem.row_bounds}
        every = [Pair(of, side, held[of]) for of, side in KINDS]
        self.pairs = [pair for pair in every if pair.there.any()]
        #: How many slacks there are, and as many prices.
        self.count = int(sum(pair.there.sum() for pair in self.pairs))

    def copied(self) -> Point:
        made = copy.copy(self)
        made.x, made.y, made.z, made.s = (held.copy() for held in (self.x, self.y, self.z, self.s))
        made.pairs = [pair.copied() for pair in self.pairs]
        return made

    def set_inside(self, slack: float, price: float) -> None:
        """Nothing but the same slack and the same price at every bound."""
        for held in (self.x, self.y, self.z, self.s):
            held[:] = 0.0
        for pair in self.pairs:
            pair.slack, pair.price = pair.there * slack, pair.there * price

    def shift(self, slack: float, price: float) -> None:
        """Every slack and every price made larger."""
        for pair in self.pairs:
            pair.slack[pair.there] += slack
            pair.price[pair.there] += price

    def violation(self) -> float:
        """How far below nought the lowest slack or price is."""
        lowest = [min(pair.slack.min(), pair.price.min()) for pair in self.pairs]
        return -float(min([0.0, *lowest]))

    def gap(self) -> float:
        """The mean of slack times price: what the search drives to nought."""
        return self._mean([(pair.slack, pair.price) for pair in self.pairs])

    def gap_after(self, step: Point, reach: float) -> float:
        """:meth:`gap` as it would be ``reach`` of the way along ``step``."""
        return self._mean([
            (pair.slack + reach * ahead.slack, pair.price + reach * ahead.price)
            for pair, ahead in zip(self.pairs, step.pairs, strict=True)
        ])

    def _mean(self, products: list[tuple[Any, Any]]) -> float:
        if not self.count:
            return 0.0
        return sum(accumulate_in_eights(0.0, *held) for held in products) / self.count

    def advance(self, step: Point, reach: float) -> None:
        """``reach`` of ``step`` taken."""
        for name in ("x", "y", "z", "s"):
            setattr(self, name, axpy(getattr(self, name), reach, getattr(step, name)))
        for pair, ahead in zip(self.pairs, step.pairs, strict=True):
            pair.slack = axpy(pair.slack, reach, ahead.slack)
            pair.price = axpy(pair.price, reach, ahead.price)

    def negate(self) -> None:
        """Every number the other way: a solve gives the step that leads away."""
        for held in (self.x, self.y, self.z, self.s):
            held *= -1.0
        for pair in self.pairs:
            pair.slack *= -1.0
            pair.price *= -1.0

    def reach(self, step: Point) -> float:
        """How much of ``step``, up to all of it, leaves every slack and price at least nought."""
        bound = 1.0
        for pair, ahead in zip(self.pairs, step.pairs, strict=True):
            for held, change in ((pair.slack, ahead.slack), (pair.price, ahead.price)):
                falling = (held >= 0.0) & (change < 0.0)
                bound = min([bound, *(-held[falling] / change[falling]).tolist()])
        return float(bound)

    def blocking(self, step: Point) -> Blocking:
        """The bound that stops ``step``: of several that stop it at once, the last kind's
        first, and of a slack and a price together the price."""
        found = Blocking(1.0)
        for pair, ahead in zip(self.pairs, step.pairs, strict=True):
            for at in reversed(range(len(pair.slack))):
                values = (pair.slack[at], ahead.slack[at], pair.price[at], ahead.price[at])
                for which, (held, change) in enumerate((values[:2], values[2:]), 1):
                    if held > 0.0 and change < 0.0 and -held / change <= found.reach:
                        found = Blocking(float(-held / change), which, *map(float, values))
        return found
