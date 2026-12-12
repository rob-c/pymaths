"""The eigenvalues and eigenvectors of a symmetric matrix: tred2 and tql2 of EISPACK.

The matrix is first made tridiagonal by Householder reflections, then diagonal by the implicit
QL iteration, and the reflections and rotations are gathered into the eigenvectors on the way.
An eigenvector's sign is whatever those steps leave it, which is why the steps are kept.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ..contraction import accumulate, fmuladd
from .loops import accumulate_in_eights

__all__ = ["eigen_symmetric"]

#: The spacing of doubles at one: an off-diagonal element this small beside the diagonal is none.
EPSILON = 2.0**-52
#: How many QL steps an eigenvalue is given. Two or so are usual.
MOST_STEPS = 30


class _Swept(NamedTuple):
    """Where one sweep of rotations ended: the last two sines, the last cosine and the one two
    rotations before it, which together give the element the sweep left beside the diagonal."""

    s: float
    s2: float
    c: float
    c3: float


def _scaled(d: Any, i: int, scale: float) -> float:
    """The row above the diagonal, scaled against overflow, and its length squared."""
    d[:i] /= scale
    return accumulate_in_eights(0.0, d[:i], d[:i])


def _similar(v: Any, d: Any, e: Any, i: int) -> None:
    """``e = V d`` of the lower triangle, the reflection kept in column ``i`` as it goes."""
    e[:i] = 0.0
    for j in range(i):
        f = float(d[j])
        v[j, i] = f
        g = fmuladd(float(v[j, j]), f, float(e[j]))
        if j + 1 < i:
            below = v[j + 1 : i, j]
            g = accumulate(g, below, d[j + 1 : i])
            e[j + 1 : i] = fmuladd(below, f, e[j + 1 : i])
        e[j] = g


def _reflected(v: Any, d: Any, e: Any, i: int, h: float) -> None:
    """The reflection applied from both sides to what is left of the matrix."""
    e[:i] /= h
    f = accumulate_in_eights(0.0, e[:i], d[:i])
    e[:i] = fmuladd(-(f / (h + h)), d[:i], e[:i])
    for j in range(i):
        f, g = float(d[j]), float(e[j])
        v[j:i, j] -= fmuladd(f, e[j:i], g * d[j:i])
        d[j] = v[i - 1, j]
        v[i, j] = 0.0


def _reduced(v: Any, d: Any, e: Any, i: int) -> float:
    """Row ``i`` reduced to its one element beside the diagonal; half the reflection's length."""
    scale = float(np.add.accumulate(np.abs(d[:i]))[-1])
    if scale == 0.0:
        e[i] = d[i - 1]
        d[:i] = v[i - 1, :i]
        v[i, :i] = 0.0
        v[:i, i] = 0.0
        return 0.0
    h = _scaled(d, i, scale)
    f = float(d[i - 1])
    g = -float(np.sqrt(h)) if f > 0 else float(np.sqrt(h))
    e[i] = scale * g
    h = fmuladd(-f, g, h)
    d[i - 1] = f - g
    _similar(v, d, e, i)
    _reflected(v, d, e, i, h)
    return h


def _gathered(v: Any, d: Any) -> None:
    """The reflections, left in ``v``'s columns, multiplied out into the transformation."""
    last = len(d) - 1
    for i in range(last):
        v[last, i] = v[i, i]
        v[i, i] = 1.0
        h = float(d[i + 1])
        if h != 0.0:
            d[: i + 1] = v[: i + 1, i + 1] / h
            for j in range(i + 1):
                g = accumulate(0.0, v[: i + 1, i + 1], v[: i + 1, j])
                v[: i + 1, j] = fmuladd(-g, d[: i + 1], v[: i + 1, j])
        v[: i + 1, i + 1] = 0.0
    d[:] = v[last]
    v[last] = 0.0
    v[last, last] = 1.0


def _tridiagonal(v: Any, d: Any, e: Any) -> None:
    """``v`` made the transformation that leaves ``d`` on the diagonal and ``e`` beside it."""
    d[:] = v[-1]
    for i in range(len(d) - 1, 0, -1):
        d[i] = _reduced(v, d, e, i)
    _gathered(v, d)
    e[:-1] = e[1:].copy()
    e[-1] = 0.0


def _hypot(x: float, y: float) -> float:
    """The C library's ``hypot``: Python's own, of any number of arguments, rounds otherwise."""
    return float(np.hypot(x, y))


def _shifted(d: Any, e: Any, at: int) -> float:
    """The shift for the eigenvalue at ``at``, taken off the diagonal from there on."""
    g, beside = float(d[at]), float(e[at])
    p = (float(d[at + 1]) - g) / (2.0 * beside)
    r = -_hypot(p, 1.0) if p < 0 else _hypot(p, 1.0)
    d[at] = beside / (p + r)
    d[at + 1] = beside * (p + r)
    h = g - float(d[at])
    d[at + 2 :] -= h
    return h


def _turned(v: Any, i: int, c: float, s: float) -> None:
    """One rotation gathered into the eigenvectors: columns ``i`` and ``i + 1`` mixed."""
    here, beyond = v[:, i].copy(), v[:, i + 1].copy()
    v[:, i + 1] = fmuladd(s, here, c * beyond)
    v[:, i] = fmuladd(c, here, -(s * beyond))


def _swept(v: Any, d: Any, e: Any, at: int, small: int) -> _Swept:
    """One QL sweep: rotations from the small element at ``small`` up to ``at``."""
    p = float(d[small])
    c = c2 = c3 = 1.0
    s = s2 = 0.0
    for i in range(small - 1, at - 1, -1):
        c3, c2, s2 = c2, c, s
        beside, here = float(e[i]), float(d[i])
        g, h = c * beside, c * p
        r = _hypot(p, beside)
        e[i + 1] = s * r
        s, c = beside / r, p / r
        p = fmuladd(c, here, -(s * g))
        d[i + 1] = fmuladd(s, fmuladd(c, g, s * here), h)
        _turned(v, i, c, s)
    return _Swept(s, s2, c, c3)


def _settled(
    v: Any, d: Any, e: Any, at: int, small: int, bound: float, shift: float
) -> float:
    """Sweeps until the element beside ``at`` is no bigger than ``bound``; every shift so far."""
    for _ in range(MOST_STEPS):
        shift += _shifted(d, e, at)
        ahead, beside = float(d[at + 1]), float(e[at + 1])
        s, s2, c, c3 = _swept(v, d, e, at, small)
        p = -s * s2 * c3 * beside * float(e[at]) / ahead
        e[at] = s * p
        d[at] = c * p
        if abs(float(e[at])) <= bound:
            return shift
    raise ArithmeticError(f"the QL iteration did not settle in {MOST_STEPS} steps")


def _diagonal(v: Any, d: Any, e: Any) -> None:
    """The tridiagonal matrix made diagonal, one eigenvalue after another."""
    shift = largest = 0.0
    for at in range(len(d)):
        largest = max(largest, abs(float(d[at])) + abs(float(e[at])))
        bound = EPSILON * largest
        small = at + int(np.argmax(np.abs(e[at:]) <= bound))
        if small > at:
            shift = _settled(v, d, e, at, small, bound, shift)
        d[at] += shift
        e[at] = 0.0


def _ordered(v: Any, d: Any) -> None:
    """The eigenvalues largest first, each swapped into place with its eigenvector."""
    for i in range(len(d) - 1):
        k = i + int(np.argmax(d[i:]))
        if k != i:
            d[[i, k]] = d[[k, i]]
            v[:, [i, k]] = v[:, [k, i]]


def eigen_symmetric(matrix: Any) -> tuple[Any, Any]:
    """The eigenvalues of a symmetric matrix, largest first, and its eigenvectors in columns.

    Only a symmetric matrix has the answer; that it is one is the caller's to see to. Of a
    matrix with an infinity or a NaN in it, every number answered is a NaN.
    """
    v = np.array(matrix, dtype=np.float64)
    d, e = np.zeros(len(v)), np.zeros(len(v))
    if not np.isfinite(v).all():
        d[:], v[:] = np.nan, np.nan
    elif len(v):
        _tridiagonal(v, d, e)
        _diagonal(v, d, e)
        _ordered(v, d)
    return d, v
