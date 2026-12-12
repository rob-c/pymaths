"""Fixed-order Gauss quadrature: CERNLIB's adaptive 8-and-16-point rule, and Gauss-Legendre.

:func:`gauss` is CERNLIB's ``DGAUSS`` (D103): the 16-point rule over an interval, accepted
where the 8-point one agrees with it and otherwise tried again on the interval's first half.
:func:`gauss_many` is the same over many intervals at once.
:func:`gauss_legendre` is one application of the rule of any order, whose nodes
:func:`legendre_nodes` finds by Newton's method on the Legendre polynomial.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..contraction import fmuladd

__all__ = [
    "folded_both", "folded_down", "folded_up", "gauss", "gauss_legendre", "gauss_many",
    "legendre_nodes",
]  # fmt: skip

#: The 8-point rule's positive nodes and weights.
X8 = (0.96028985649753623, 0.79666647741362674, 0.52553240991632899, 0.18343464249564980)
W8 = (0.10122853629037626, 0.22238103445337447, 0.31370664587788729, 0.36268378337836198)
#: The 16-point rule's positive nodes and weights.
X16 = (
    0.98940093499164993, 0.94457502307323258, 0.86563120238783174, 0.75540440835500303,
    0.61787624440264375, 0.45801677765722739, 0.28160355077925891, 0.09501250983763744,
)  # fmt: skip
W16 = (
    0.02715245941175409, 0.06225352393864789, 0.09515851168249278, 0.12462897125553387,
    0.14959598881657673, 0.16915651939500254, 0.18260341504492359, 0.18945061045506850,
)  # fmt: skip

#: How short an interval may grow, as CERNLIB's constant has it, before the rule gives up.
SHORTEST = 5.0 / 1000


def _pairs(f: Callable[[float], float], centre: float, half: float, nodes: Sequence[float],
           weights: Sequence[float]) -> float:  # fmt: skip
    """The weighted sum of the values either side of the centre."""
    total = 0.0
    for node, weight in zip(nodes, weights, strict=True):
        away = half * node
        total = fmuladd(weight, f(centre + away) + f(centre - away), total)
    return total


def gauss(f: Callable[[float], float], a: float, b: float, epsabs: float,
          epsrel: float) -> tuple[float, float, bool]:  # fmt: skip
    """The integral of ``f`` over ``[a, b]``, its last interval's error, and whether it was met.

    Where an interval has shrunk to nothing without the two rules agreeing, the answer is the
    8-point sum alone - CERNLIB's, unscaled - and the last figure is false.
    """
    if a == b:
        return 0.0, 0.0, True
    shortest = SHORTEST / abs(b - a)
    total, low, high = 0.0, a, b
    while True:
        centre, half = 0.5 * (high + low), 0.5 * (high - low)
        s8 = _pairs(f, centre, half, X8, W8)
        s16 = half * _pairs(f, centre, half, X16, W16)
        error = abs(fmuladd(-half, s8, s16))
        if error <= epsabs or error <= epsrel * abs(s16):
            total += s16
            if high == b:
                return total, error, True
            low, high = high, b
        else:
            high = centre
            if 1.0 + shortest * abs(half) == 1:
                return s8, error, False


def _pairs_of_many(f: Callable[[Any], Any], centre: Any, half: Any, nodes: Sequence[float],
                   weights: Sequence[float]) -> Any:  # fmt: skip
    """:func:`_pairs` for each of several intervals, the function asked for all in one call."""
    away = np.multiply.outer(np.asarray(nodes), half)
    values = np.asarray(f(np.concatenate([centre + away, centre - away]).ravel()))
    up, down = values.reshape(2, len(nodes), len(half))
    total = np.zeros(len(half))
    for at, weight in enumerate(weights):
        total = fmuladd(weight, up[at] + down[at], total)
    return total


def gauss_many(f: Callable[[Any], Any], a: Any, b: Any, epsabs: float,
               epsrel: float) -> tuple[Any, Any]:  # fmt: skip
    """:func:`gauss` from each ``a`` to its ``b``, with ``f`` asked for an array of points at a
    time: the integrals, and which of them were met.

    Every interval is halved by itself and each sum is added in the order :func:`gauss` adds
    it, so the numbers are the ones it gives; only the function's calls are shared.
    """
    low, ends = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    high, totals = ends.copy(), np.zeros(len(low))
    met = np.ones(len(low), dtype=bool)
    at = np.flatnonzero(low != ends)
    shortest = np.zeros(len(low))
    shortest[at] = SHORTEST / abs(ends[at] - low[at])
    while len(at):
        centre, half = 0.5 * (high[at] + low[at]), 0.5 * (high[at] - low[at])
        s8 = _pairs_of_many(f, centre, half, X8, W8)
        s16 = half * _pairs_of_many(f, centre, half, X16, W16)
        error = abs(fmuladd(-half, s8, s16))
        good = (error <= epsabs) | (error <= epsrel * abs(s16))
        lost = ~good & (1.0 + shortest[at] * abs(half) == 1)
        totals[at[good]] += s16[good]
        totals[at[lost]], met[at[lost]] = s8[lost], False
        done = lost | (good & (high[at] == ends[at]))
        low[at[good]], high[at[good]] = high[at[good]], ends[at[good]]
        high[at[~good]] = centre[~good]
        at = at[~done]
    return totals, met


def _legendre(count: int, z: float) -> tuple[float, float]:
    """The Legendre polynomial of order ``count`` at ``z``, by its recurrence, and its slope."""
    p1, p2 = 1.0, 0.0
    for j in range(count):
        p1, p2 = ((2.0 * j + 1.0) * z * p1 - j * p2) / (j + 1.0), p1
    return p1, count * (z * p1 - p2) / (z * z - 1.0)


def legendre_nodes(count: int, precision: float) -> tuple[list[float], list[float]]:
    """The nodes and weights of the ``count``-point rule, each node to within ``precision``."""
    nodes, weights = [0.0] * count, [0.0] * count
    for i in range((count + 1) // 2):
        z, step = math.cos(math.pi * (i + 0.75) / (count + 0.5)), math.inf
        while abs(step) > precision:
            value, slope = _legendre(count, z)
            step = value / slope
            z -= step
        nodes[i], nodes[count - i - 1] = -z, z
        weights[i] = weights[count - i - 1] = 2.0 / ((1.0 - z * z) * slope * slope)
    return nodes, weights


def gauss_legendre(f: Callable[[float], float], a: float, b: float,
                   rule: tuple[Sequence[float], Sequence[float]]) -> float:  # fmt: skip
    """One application of a rule :func:`legendre_nodes` made, over ``[a, b]``."""
    centre, half = (b + a) / 2, (b - a) / 2
    total = 0.0
    for node, weight in zip(*rule, strict=True):
        total += weight * f(centre + half * node)
    return total * half


def folded_up(f: Callable[[float], float], a: float) -> Callable[[float], float]:
    """``f`` from ``a`` upwards, as a function over ``(0, 1]``."""

    def mapped(x: float) -> float:
        out = 1.0 / x - 1.0
        return f(a + out) * math.pow(out + 1.0, 2)

    return mapped


def folded_down(f: Callable[[float], float], b: float) -> Callable[[float], float]:
    """``f`` from minus infinity up to ``b``, as a function over ``(0, 1]``."""

    def mapped(x: float) -> float:
        out = 1.0 / x - 1.0
        return f(b - out) * math.pow(out + 1.0, 2)

    return mapped


def folded_both(f: Callable[[float], float]) -> Callable[[float], float]:
    """``f`` over the whole line, as a function over ``(0, 1]``."""
    up, down = folded_up(f, 0.0), folded_down(f, 0.0)
    return lambda x: up(x) + down(x)
