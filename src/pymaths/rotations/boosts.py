"""Boosts, and the rotations of space and time they are some of, as sixteen numbers.

A boost is symmetric, so it is kept as the ten numbers on and over its diagonal: ``xx xy xz xt
yy yz yt zz zt tt``.
"""

from __future__ import annotations

import math

from ..contraction import fmuladd
from .arithmetic import Four, Matrix, Three, dot, quotient, scaled

__all__ = [
    "AT_REST", "Lorentz", "Symmetric", "boost_along", "boost_matrix", "boost_numbers",
    "boost_velocity", "gamma_of", "invert_boost", "invert_lorentz", "lorentz_from_matrix",
    "multiply_lorentz", "rectified_velocity", "turn_lorentz",
]  # fmt: skip

Lorentz = tuple[float, ...]
Symmetric = tuple[float, float, float, float, float, float, float, float, float, float]
#: The boost of something that stays where it is.
AT_REST: Symmetric = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0)


def boost_numbers(beta: Three) -> Symmetric | None:
    """The ten numbers of the boost by the velocity ``beta``; none at the speed of light."""
    x, y, z = beta
    squared = dot(x, x, y, y, z, z)
    if squared >= 1:
        return None
    gamma = 1.0 / math.sqrt(1.0 - squared)
    share = gamma * gamma / (1.0 + gamma)
    return (fmuladd(share * x, x, 1.0), share * x * y, share * x * z, gamma * x,
            fmuladd(share * y, y, 1.0), share * y * z, gamma * y,
            fmuladd(share * z, z, 1.0), gamma * z, gamma)  # fmt: skip


def boost_velocity(b: Symmetric) -> Three:
    """The velocity of a boost."""
    return scaled((b[3], b[6], b[8]), quotient(1.0, b[9]))


def rectified_velocity(b: Symmetric) -> Three:
    """The velocity a boost whose numbers have drifted is put right to, not over light's."""
    beta = boost_velocity(b)
    squared = dot(beta[0], beta[0], beta[1], beta[1], beta[2], beta[2])
    return scaled(beta, 1.0 / math.sqrt(squared)) if squared >= 1 else beta


def invert_boost(b: Symmetric) -> Symmetric:
    """The boost the other way."""
    return b[0], b[1], b[2], -b[3], b[4], b[5], -b[6], b[7], -b[8], b[9]


def boost_matrix(b: Symmetric) -> Lorentz:
    """The sixteen numbers of a boost."""
    return (b[0], b[1], b[2], b[3], b[1], b[4], b[5], b[6], b[2], b[5], b[7], b[8],
            b[3], b[6], b[8], b[9])  # fmt: skip


def gamma_of(beta: float) -> float | None:
    """Lorentz's factor of a speed; none at that of light."""
    squared = beta * beta
    return None if squared >= 1 else 1.0 / math.sqrt(1.0 - squared)


def boost_along(axis: int, beta: float, gamma: float, v: Four) -> Four:
    """A four-vector boosted along one axis, which leaves the other two as they are."""
    moved = list(v)
    moved[axis] = dot(gamma, v[axis], gamma * beta, v[3])
    moved[3] = dot(gamma * beta, v[axis], gamma, v[3])
    return moved[0], moved[1], moved[2], moved[3]


def turn_lorentz(m: Lorentz, v: Four) -> Four:
    """The four-vector the sixteen numbers make of ``v``."""
    x, y, z, t = (dot(m[at], v[0], m[at + 1], v[1], m[at + 2], v[2], m[at + 3], v[3])
                  for at in (0, 4, 8, 12))  # fmt: skip
    return x, y, z, t


def multiply_lorentz(a: Lorentz, b: Lorentz) -> Lorentz:
    """``a b``, what ``b`` does and then what ``a`` does."""
    columns = [turn_lorentz(a, (b[at], b[at + 4], b[at + 8], b[at + 12])) for at in range(4)]
    return tuple(column[row] for row in range(4) for column in columns)


def invert_lorentz(m: Lorentz) -> Lorentz:
    """What undoes it: the transpose, with the signs of what mixes space and time changed."""
    return tuple((-1.0 if (row == 3) != (column == 3) else 1.0) * m[4 * column + row]
                 for row in range(4) for column in range(4))  # fmt: skip


def lorentz_from_matrix(m: Matrix) -> Lorentz:
    """A rotation of space, which leaves time as it is."""
    return (*m[:3], 0.0, *m[3:6], 0.0, *m[6:], 0.0, 0.0, 0.0, 0.0, 1.0)
