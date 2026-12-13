"""Roots of as many functions as there are variables, by the methods GSL's ``multiroots`` has.

:class:`Hybrid` is Powell's hybrid method as MINPACK's ``hybrd`` made it: a Newton step where
it is trusted and one bent towards the steepest descent where it is not, over a Jacobian that
Broyden's rank-one change keeps up to date, measured again only after two steps that failed.
:class:`Newton` is the plain step over a new Jacobian each time, damped or not, and
:class:`Broyden` his own method, which mends the Jacobian's inverse instead. An instance is
advanced one :meth:`iterate` at a time, so that the caller decides when the root is good enough.

The systems are small, and their arithmetic is done here and not by a linear algebra library,
which picks its routines, and so its rounding, by the processor it finds. How near nothing the
functions end is nothing but rounding, and it is printed: a product and a sum are rounded once
where ROOT's compiler would have them so, and the same on every machine of a kind.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .contraction import fmuladd

__all__ = ["Broyden", "Hybrid", "Newton", "NoProgress", "Singular", "solver"]

Array = np.ndarray[Any, Any]
System = Callable[[Array], Array]

#: The step of a differenced derivative, as a fraction of the coordinate: ``sqrt(epsilon)``.
STEP = 2.0**-26
#: The first trust region, in units of the start's own size.
FACTOR = 100.0


class NoProgress(ArithmeticError):
    """Ten steps running, or five new Jacobians, that brought the functions no nearer nothing."""


class Singular(ArithmeticError):
    """A coordinate that none of the functions depends on, so that no step can be found."""


def _jacobian(system: System, x: Array, f: Array) -> Array:
    """The functions' slopes by every coordinate, each by one forward difference."""
    found = np.empty((len(f), len(x)))
    for at, value in enumerate(x):
        step = STEP * abs(value) or STEP
        moved = x.copy()
        moved[at] = value + step
        found[:, at] = (system(moved) - f) / step
    if not found.any(axis=0).all():
        raise Singular("none of the functions depends on one of the coordinates")
    return found


def _eliminated(matrix: Array, right: Array) -> Array:
    """What ``matrix`` takes to each column of ``right``, by elimination from the largest pivot
    of each column down."""
    rows = [[*row, *sides] for row, sides in zip(matrix.tolist(), right.tolist(), strict=True)]
    size = len(rows)
    for at in range(size):
        best = max(range(at, size), key=lambda row: abs(rows[row][at]))
        rows[at], rows[best] = rows[best], rows[at]
        if rows[at][at] == 0.0:
            raise np.linalg.LinAlgError("Singular matrix")
        for row in rows[at + 1 :]:
            _less(row, row[at] / rows[at][at], rows[at], at + 1)
    for at in reversed(range(size)):
        for below in range(at + 1, size):
            _less(rows[at], rows[at][below], rows[below], size)
        rows[at][size:] = [value / rows[at][at] for value in rows[at][size:]]
    return np.array([row[size:] for row in rows])


def _less(row: list[float], times: float, other: list[float], start: int) -> None:
    """Take ``times`` the ``other`` row from ``row``, from the column ``start`` on."""
    for at in range(start, len(row)):
        row[at] = fmuladd(-times, other[at], row[at])


def _inverse(matrix: Array) -> Array:
    return _eliminated(matrix, np.eye(len(matrix)))


def _times(matrix: Array, vector: Array) -> Array:
    """The product of a matrix and a vector."""
    return np.asarray(np.sum(matrix * vector, axis=1))


def _solved(matrix: Array, right: Array) -> Array:
    """The step ``matrix`` says, or no number at all where it says none."""
    try:
        return _eliminated(matrix, right[:, None])[:, 0]
    except np.linalg.LinAlgError:
        return np.full(len(right), math.nan)


def _norm(vector: Array) -> float:
    return float(np.sqrt(np.sum(vector * vector)))


class _Stepper:
    """Where a method stands: the point ``x``, the functions ``f`` there, the last step ``dx``."""

    def __init__(self, system: System, start: Sequence[float], slopes: System | None) -> None:
        self.system = system
        self.x = np.array(start, dtype=np.float64)
        self.f = np.asarray(system(self.x), dtype=np.float64)
        self.dx = np.zeros(len(self.x))
        self._slopes = slopes

    def slopes(self) -> Array:
        """The Jacobian here: the caller's own, or measured."""
        if self._slopes is not None:
            return np.array(self._slopes(self.x), dtype=np.float64)
        return _jacobian(self.system, self.x, self.f)


class Newton(_Stepper):
    """Newton's method; ``damped``, a step that takes the functions further away is shortened."""

    def __init__(self, system: System, start: Sequence[float], slopes: System | None = None,
                 damped: bool = False) -> None:  # fmt: skip
        super().__init__(system, start, slopes)
        self.damped = damped

    def iterate(self) -> None:
        """One step from here."""
        step, share, before = _solved(self.slopes(), self.f), 1.0, _norm(self.f)
        while True:
            x = self.x - share * step
            f = np.asarray(self.system(x), dtype=np.float64)
            after = _norm(f)
            if not (self.damped and after > before and share > np.finfo(float).eps):
                break
            share *= _shortened(before, after)
        self.x, self.f, self.dx = x, f, -share * step


def _shortened(before: float, after: float) -> float:
    """What share of a step that took the functions from ``before`` to ``after`` is tried next."""
    ratio = after / before
    return (math.sqrt(1.0 + 6.0 * ratio) - 1.0) / (3.0 * ratio)


def _gain(before: float, after: float, none: float) -> float:
    """What fraction of the functions' square a step takes away; ``none`` if it takes nothing."""
    return 1.0 - (after / before) ** 2 if after < before else none


class Broyden(_Stepper):
    """Broyden's method: the Jacobian's inverse, mended by what each step was found to do."""

    def __init__(self, system: System, start: Sequence[float]) -> None:
        super().__init__(system, start, None)
        self.inverse = _inverse(self.slopes())

    def iterate(self) -> None:
        """One step from here, its length cut where it leads away, and the Jacobian measured
        again where that was not enough."""
        before, share = _norm(self.f), 1.0
        step = -_times(self.inverse, self.f)
        trial = self._at(step)
        while _norm(trial) > before and share > 0.1:
            share *= _shortened(before, _norm(trial))
            trial = self._at(share * step)
        if _norm(trial) > before:
            self.inverse, share = _inverse(self.slopes()), 1.0
            step = -_times(self.inverse, self.f)
            trial = self._at(step)
        self.dx = share * step
        found = _times(self.inverse, trial - self.f)
        self.inverse = self.inverse + np.outer(
            self.dx - found, _times(self.inverse.T, step) / float(np.sum(step * found)))
        self.x, self.f = self.x + self.dx, trial

    def _at(self, step: Array) -> Array:
        return np.asarray(self.system(self.x + step), dtype=np.float64)


class Hybrid(_Stepper):
    """Powell's hybrid method; ``scaled``, each coordinate is measured by its own slopes."""

    def __init__(self, system: System, start: Sequence[float], slopes: System | None = None,
                 scaled: bool = True) -> None:  # fmt: skip
        super().__init__(system, start, slopes)
        self.scaled, self.accepted = scaled, 0
        self.failed = self.succeeded = self.slow = self.slow_slopes = 0
        self.matrix = self.slopes()
        self.scale = self._columns() if scaled else np.ones(len(self.x))
        self.region = self._first_region()

    def _columns(self) -> Array:
        sizes = np.sqrt(np.sum(self.matrix * self.matrix, axis=0))
        return np.where(sizes == 0, 1.0, sizes)

    def _first_region(self) -> float:
        return FACTOR * _norm(self.scale * self.x) or FACTOR

    def iterate(self) -> None:
        """One step from here - which may be found wanting, and leave the point where it was."""
        step = self._step()
        trial = np.asarray(self.system(self.x + step), dtype=np.float64)
        predicted = _times(self.matrix, step)
        length, change = _norm(self.scale * step), trial - self.f
        gained = _gain(_norm(self.f), _norm(trial), -1.0)
        promised = _gain(_norm(self.f), _norm(self.f + predicted), 0.0)
        kept = gained / promised if promised > 0 else 0.0
        if self.accepted == 0:  # until a step is taken, the region is the one that was tried
            self.region = min(self.region, length)
        self._trust(kept, length)
        self.dx = step
        if kept >= 0.0001:
            self.x, self.f, self.accepted = self.x + step, trial, self.accepted + 1
        self.slow = 0 if gained >= 0.001 else self.slow + 1
        self.slow_slopes = 0 if gained >= 0.1 else self.slow_slopes
        if self.failed == 2:
            self._measured_again()
        else:
            self._mended(step, change - predicted, length)

    def _mended(self, step: Array, missed: Array, length: float) -> None:
        """Broyden's rank-one change: the Jacobian that would have foreseen this step."""
        with np.errstate(all="ignore"):  # a step of no length says nothing, as in GSL
            lean = self.scale * self.scale * step / length
            self.matrix = self.matrix + np.outer(missed / length, lean)
        if self.slow_slopes == 5 or self.slow == 10:
            raise NoProgress("the iteration is not making any progress")

    def _trust(self, kept: float, length: float) -> None:
        """The region the next step is kept in, by what share of this one's promise it kept."""
        if kept < 0.1:
            self.succeeded, self.failed = 0, self.failed + 1
            self.region *= 0.5
            return
        self.failed, self.succeeded = 0, self.succeeded + 1
        if kept >= 0.5 or self.succeeded > 1:
            self.region = max(self.region, length / 0.5)
        if abs(kept - 1.0) <= 0.1:
            self.region = length / 0.5

    def _measured_again(self) -> None:
        self.matrix, self.slow_slopes = self.slopes(), self.slow_slopes + 1
        if self.accepted == 0:
            self.scale = self._columns() if self.scaled else self.scale
            self.region = self._first_region()
        elif self.scaled:
            self.scale = np.maximum(self.scale, self._columns())

    def _step(self) -> Array:
        """Powell's dogleg: Newton's step, or as much of it and of the descent as the region
        holds."""
        newton = _solved(self.matrix, -self.f)
        wanted = _norm(self.scale * newton)
        if wanted <= self.region:
            return newton
        down = -_times(self.matrix.T, self.f) / self.scale
        steepness = _norm(down)
        if steepness == 0:
            return self.region / wanted * newton
        down = down / steepness / self.scale
        bend = _norm(_times(self.matrix, down))
        lowest = steepness / bend / bend
        if lowest > self.region:
            return self.region * down
        share = self._share(lowest / self.region, self.region / wanted, steepness, wanted)
        return share * newton + (1.0 - share) * lowest * down

    def _share(self, short: float, held: float, steepness: float, wanted: float) -> float:
        """How much of Newton's step takes the dogleg just to the edge of the region."""
        size = _norm(self.f)
        first = size / steepness * (size / wanted) * short
        edge = first - held
        under = edge * edge + (1.0 - held * held) * (1.0 - short * short)
        return held * (1.0 - short * short) / (first - held * short * short + math.sqrt(under))


def solver(name: str, system: System, start: Sequence[float], slopes: System | None = None
           ) -> Broyden | Hybrid | Newton:  # fmt: skip
    """The method of that name, as GSL names them: ``hybrids``, ``hybrid``, ``dnewton`` and
    ``broyden`` measure the functions' slopes; ``hybridsj``, ``hybridj``, ``newton`` and
    ``gnewton`` ask ``slopes``."""
    if name == "broyden":
        return Broyden(system, start)
    if "newton" in name:
        return Newton(system, start, slopes, damped=name == "gnewton")
    return Hybrid(system, start, slopes, scaled=name.startswith("hybrids"))
