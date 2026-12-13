"""The two searches: Mehrotra's predictor and corrector, and Gondzio's further corrections."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from ..contraction import fmuladd
from .point import Point
from .problem import Problem
from .residual import Residual
from .system import System

__all__ = ["Gondzio", "InteriorPoint", "Mehrotra", "Progress", "Status", "solve"]


class Status(IntEnum):
    """How a search ended."""

    SOLVED = 0
    NOT_FINISHED = 1
    TOO_MANY = 2
    INFEASIBLE = 3
    UNKNOWN = 4


class Progress(NamedTuple):
    """How a search stands, for whoever watches: at ``stage`` 0 as an iteration starts, at 2
    once its predictor has chosen the centring, and at 1 when the search is over."""

    stage: int
    iteration: int
    gap: float
    size: float
    mean: float
    reach: float
    centring: float
    corrections: int
    status: Status


class InteriorPoint:
    """What both methods share: where they start, how far a step goes, and when they stop."""

    #: The mean slack times price, and the residuals beside the data, that are small enough.
    mean_tolerance = 1.0e-8
    size_tolerance = 1.0e-8
    #: The part of the way to the first bound that a step is always allowed.
    least = 0.99
    #: The exponent of the centring: how much a good predictor is trusted.
    trust = 3.0
    #: The iterations after which the search is given up.
    most = 100

    def __init__(self, watch: Callable[[Progress], None] | None = None) -> None:
        self.watch = watch
        self.iterations = 0
        self.corrections = 0
        self.scale = 0.0
        self._means: list[float] = []
        self._sizes: list[float] = []
        self._merits: list[float] = []

    def solve(self, problem: Problem, at: Point, left: Residual) -> Status:
        """Move ``at`` to the solution, leaving in ``left`` what is left unsatisfied there."""
        self.scale = problem.size()
        self._means, self._sizes, self._merits = [], [], []
        system, step = System(problem), Point(problem)
        self._start(problem, system, at, left, step)
        self.iterations, self.corrections = 0, 0
        mean, reach, centring = at.gap(), 1.0, 1.0
        while True:
            self.iterations += 1
            left.measure(problem, at)
            status = self._status(left, mean)
            if status is not Status.NOT_FINISHED:
                break
            self._tell(0, left, mean, reach, centring, status)
            centring = self._predict(system, at, left, step, mean)
            self._tell(2, left, mean, reach, centring, status)
            left.add_products(step, -centring * mean)
            system.solve(at, left, step)
            step.negate()
            step = self._corrected(system, at, step, centring * mean)
            reach = self._length(at, step)
            at.advance(step, reach)
            mean = at.gap()
        self._tell(1, left, mean, reach, centring, status)
        return status

    def _tell(
        self, stage: int, left: Residual, mean: float, reach: float, centring: float,
        status: Status,
    ) -> None:
        if self.watch is not None:
            self.watch(Progress(stage, self.iterations, left.gap, left.size, mean, reach,
                                centring, self.corrections, status))  # fmt: skip

    def _start(
        self, problem: Problem, system: System, at: Point, left: Residual, step: Point
    ) -> None:
        """One full step from the middle of nowhere, and then well inside every bound."""
        root = float(np.sqrt(self.scale))
        at.set_inside(root, root)
        left.measure(problem, at)
        left.multiply_out(at)
        system.factor(at)
        system.solve(at, left, step)
        step.negate()
        at.advance(step, 1.0)
        inside = 1.0e3 + 2 * at.violation()
        at.shift(inside, inside)

    def _predict(
        self, system: System, at: Point, left: Residual, step: Point, mean: float
    ) -> float:
        """The step that would end the search were the problem linear, and - from how much of it
        can be taken - how much of the next one is to go to the middle instead."""
        left.multiply_out(at)
        system.factor(at)
        system.solve(at, left, step)
        step.negate()
        return float((at.gap_after(step, at.reach(step)) / mean) ** self.trust) if mean else 0.0

    def _corrected(self, system: System, at: Point, step: Point, aim: float) -> Point:
        """The step to take: here, the predictor's and corrector's own."""
        return step

    def _length(self, at: Point, step: Point) -> float:
        """How much of the step to take: to where the bound it first meets is left with a fair
        share of slack times price, and never less than :attr:`least` of the way."""
        found = at.blocking(step)
        target = at.gap_after(step, found.reach) / (1.0 / (1.0 - self.least))
        length = 1.0
        if found.which == 1:
            rest = fmuladd(found.reach, found.price_step, found.price)
            length = (-found.slack + target / rest) / found.slack_step
        elif found.which == 2:
            rest = fmuladd(found.reach, found.slack_step, found.slack)
            length = (-found.price + target / rest) / found.price_step
        return max(length, self.least * found.reach) * 0.99999999

    def _status(self, left: Residual, mean: float) -> Status:
        """Whether to go on. A search is given up that has gone far back, or is getting no
        nearer, or whose slacks vanish while its residuals do not."""
        size = left.size
        merit = (size + abs(left.gap)) / self.scale
        self._means.append(mean)
        self._sizes.append(size)
        self._merits.append(min([merit, *self._merits[-1:]]))
        if self.iterations >= self.most:
            return Status.TOO_MANY
        if mean <= self.mean_tolerance and size <= self.size_tolerance * self.scale:
            return Status.SOLVED
        if len(self._means) > 10 and merit >= max(1.0e-8, 1.0e4 * self._merits[-1]):
            return Status.INFEASIBLE
        return Status.UNKNOWN if self._stuck() or self._lopsided() else Status.NOT_FINISHED

    def _stuck(self) -> bool:
        """Whether thirty iterations have not brought the search twice as near."""
        return len(self._merits) > 30 and self._merits[-1] >= 0.5 * self._merits[-31]

    def _lopsided(self) -> bool:
        """Whether the slacks have gone down far faster than the residuals."""
        if self._sizes[-1] / self.scale <= self.size_tolerance:
            return False
        with np.errstate(divide="ignore", invalid="ignore"):
            first, last = (np.float64(self._sizes[at]) / self._means[at] for at in (0, -1))
            return bool(last / first >= 1.0e8)


class Mehrotra(InteriorPoint):
    """Mehrotra's predictor-corrector, one corrector to a predictor."""


class Gondzio(InteriorPoint):
    """Gondzio's: the step corrected again, up to three times, while that makes it longer."""

    #: How many corrections, at most.
    further = 3
    #: The step length a correction aims at: so much more, and so much longer.
    add, stretch = 0.08, 1.08
    #: How much longer a step must come out for its correction to be kept.
    worth = 0.005
    #: The box the products are to be brought into, beside what the centring aims at.
    low, high = 0.1, 10.0

    def _corrected(self, system: System, at: Point, step: Point, aim: float) -> Point:
        reach, self.corrections = at.reach(step), 0
        while self.corrections < self.further and reach < 1.0:
            better = self._correction(system, at, step, reach, aim)
            longer = at.reach(better)
            if longer != 1.0 and longer < (1.0 + self.worth) * reach:
                break
            step, reach = better, longer
            self.corrections += 1
        return step

    def _correction(
        self, system: System, at: Point, step: Point, reach: float, aim: float
    ) -> Point:
        """``step`` with its products corrected for where it would lead if it were longer."""
        ahead, left = at.copied(), Residual(at)
        ahead.advance(step, min(fmuladd(self.stretch, reach, self.add), 1.0))
        left.multiply_out(ahead)
        left.project(at, aim * self.low, aim * self.high)
        system.solve(at, left, ahead)
        ahead.advance(step, 1.0)
        return ahead


def solve(problem: Problem, method: type[InteriorPoint] = Gondzio) -> Point:
    """The solution, or ``ValueError`` if the search ends without one."""
    at, search = Point(problem), method()
    status = search.solve(problem, at, Residual(at))
    if status is not Status.SOLVED:
        raise ValueError(f"no solution was found: {status.name.lower().replace('_', ' ')}")
    return at
