"""The sums of products every rotation is worked out by, rounded as a C++ compiler rounds them.

Each formula here is one expression in ROOT's GenVector, so on a machine that fuses a multiply
and an add each one is rounded once for every product but one: :func:`dot` is that, for as many
products as are written one after another.
"""

from __future__ import annotations

import math

from ..contraction import fmuladd

__all__ = ["Four", "Matrix", "Three", "cross", "dot", "quotient", "scaled", "transposed", "unit"]

Three = tuple[float, float, float]
Four = tuple[float, float, float, float]
#: The nine numbers of a rotation, a row after another.
Matrix = tuple[float, float, float, float, float, float, float, float, float]


def dot(a: float, b: float, c: float, d: float, *more: float) -> float:
    """``a * b + c * d + ...`` as one expression; a product taken away has a factor negated."""
    total = fmuladd(a, b, c * d)
    for at in range(0, len(more), 2):
        total = fmuladd(more[at], more[at + 1], total)
    return total


def quotient(a: float, b: float) -> float:
    """``a / b`` as C divides: by nought it is an infinity, or not a number."""
    if b:
        return a / b
    if a == 0 or math.isnan(a):
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def scaled(v: Three, factor: float) -> Three:
    """The vector ``factor`` times as long."""
    return v[0] * factor, v[1] * factor, v[2] * factor


def unit(v: Three) -> Three:
    """``v`` at unit length, by the reciprocal of its length; a vector of none is kept."""
    length = math.sqrt(dot(v[0], v[0], v[1], v[1], v[2], v[2]))
    return scaled(v, 1.0 / length) if length else v


def cross(a: Three, b: Three) -> Three:
    """The vector product."""
    return (dot(a[1], b[2], -b[1], a[2]), dot(a[2], b[0], -b[2], a[0]),
            dot(a[0], b[1], -b[0], a[1]))  # fmt: skip


def transposed(m: Matrix) -> Matrix:
    """The rows as columns, which is what undoes a rotation."""
    return m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]
