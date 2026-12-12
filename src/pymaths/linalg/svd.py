"""The singular values of a matrix, by Golub and Reinsch: bidiagonal first, then diagonal.

Householder reflections from both sides leave the diagonal and the elements beside it, and
shifted QR sweeps of Givens rotations then do away with those. The signs of the singular
vectors are what the reflections and the sweeps make them.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ..contraction import fmuladd
from .loops import accumulate_in_eights, summed
from .symmetric import EPSILON, hypot

__all__ = ["Unsettled", "decompose_svd"]

#: How many sweeps are allowed for every column.
_SWEEPS = 10


class Unsettled(np.linalg.LinAlgError):
    """The sweeps did not make the matrix diagonal."""


class _Reflection(NamedTuple):
    """A reflection that leaves of a vector only its element ``at``: the vector itself, and the
    two numbers the element's place in it is taken by."""

    vector: Any
    up: float
    beta: float
    at: int


def _reflection(vector: Any, at: int) -> _Reflection:
    """The reflection that does away with ``vector`` beyond ``at``; none, for one of noughts."""
    vector = vector.copy()
    largest = float(np.abs(vector[at:]).max())
    if largest <= 0.0:
        return _Reflection(vector, 0.0, 0.0, at)
    here = float(vector[at])
    square = (here / largest) * (here / largest)
    rest = vector[at + 1 :] / largest
    length = largest * float(np.sqrt(accumulate_in_eights(square, rest, rest)))
    if here > 0.0:
        length = -length
    up = here - length
    return _Reflection(vector, up, 1.0 / (length * up), at)


def _reflect(reflection: _Reflection, columns: Any, adjacent: bool) -> None:
    """The reflection applied to every column given, where they stand; ``adjacent`` where they
    are the rows of the matrix, or its only column."""
    vector, up, beta, at = reflection
    inside = slice(at + 1, len(vector))
    total = summed(columns[at] * up, columns[inside], vector[inside], adjacent) * beta
    columns[at] = fmuladd(total, up, columns[at])
    columns[inside] = fmuladd(total, vector[inside, None], columns[inside])


def _bidiagonal(v: Any, u: Any) -> tuple[Any, Any]:
    """``v`` reduced to a diagonal and the elements above it, which are answered; the
    reflections from the left gathered in ``u``, and those from the right in ``v``."""
    rows, size = v.shape
    kept: list[_Reflection] = []
    for i in range(size):
        if i < size - 1 or rows > size:
            left = _reflection(v[:, i], i)
            _reflect(left, v[:, i:], size == 1)
            _reflect(left, u, rows == 1)
        if i < size - 2:
            right = _reflection(v[i], i + 1)
            kept.append(right)
            _reflect(right, v[i:].T, True)
            v[i, i + 2 :] = right.vector[i + 2 :]
    diagonal = np.diagonal(v).copy()
    beside = np.concatenate(([0.0], np.diagonal(v, 1)[: size - 1]))
    v[:size] = np.eye(size)
    for i in range(len(kept) - 1, -1, -1):
        _reflect(kept[i], v[:size, i:], False)
    return diagonal, beside


def _givens(x: float, y: float) -> tuple[float, float, float]:
    """The rotation that turns ``(x, y)`` into ``(r, 0)``: its cosine, its sine, and ``r``."""
    if abs(x) > abs(y):
        w = y / x
        q = hypot(1.0, w)
        c = -(1.0 / q) if x < 0.0 else 1.0 / q
        return c, c * w, abs(x) * q
    if y != 0:
        w = x / y
        q = hypot(1.0, w)
        s = -(1.0 / q) if y < 0.0 else 1.0 / q
        return s * w, s, abs(y) * q
    return 1.0, 0.0, x


def _turned(x: Any, y: Any, c: float, s: float) -> tuple[Any, Any]:
    """``x`` and ``y``, numbers or whole columns, turned by a rotation."""
    return fmuladd(x, c, y * s), fmuladd(-x, s, y * c)


class _Sweeps:
    """The bidiagonal matrix on its way to a diagonal one, with the vectors of both sides."""

    def __init__(self, v: Any, u: Any, diagonal: Any, beside: Any) -> None:
        self.v, self.u = v, u
        self.s: list[float] = diagonal.tolist()
        self.e: list[float] = beside.tolist()
        largest = [abs(s) + abs(e) for s, e in zip(self.s[1:], self.e[1:], strict=True)]
        self.small = EPSILON * max([self.s[0], *largest])

    def _cleared(self, k: int) -> None:
        """A singular value of nought at ``k``: the element beside it rotated away."""
        left, self.e[k] = self.e[k], 0.0
        for i in range(k - 1, -1, -1):
            c, s, self.s[i] = _givens(self.s[i], left)
            if i > 0:
                self.e[i], left = _turned(self.e[i], 0.0, c, s)
            self.v[:, i], self.v[:, k] = _turned(self.v[:, i].copy(), self.v[:, k].copy(), c, s)

    def _split(self, k: int) -> int:
        """Where the block that ends at ``k`` begins: at a nought beside the diagonal, or at
        the first row."""
        at = k
        while at > 0 and not abs(self.e[at]) < self.small:
            at -= 1
        return at

    def _shift(self, k: int, first: int) -> float:
        """The sweep's first element, shifted by an eigenvalue of the last two rows."""
        before, last, top = self.s[k - 1], self.s[k], self.s[first]
        above, beside = self.e[k - 1], self.e[k]
        if top == 0.0 or beside == 0.0 or before == 0.0:
            return _plain_shift(before, last, above, top)
        f = fmuladd(before - last, before + last, (above - beside) * (above + beside))
        f /= 2.0 * beside * before
        g = hypot(1.0, f)
        t = f + g if f >= 0.0 else f - g
        return fmuladd(top - last, top + last, beside * (before / t - beside)) / top

    def _sweep(self, k: int, first: int) -> None:
        """One QR sweep of the block from ``first`` to ``k``."""
        s, e = self.s, self.e
        bulge = 0.0
        start = self._shift(k, first)
        for i in range(first, k):
            if i == first:
                cs, sn, _ = _givens(start, e[i + 1])
            else:
                cs, sn, e[i] = _givens(e[i], bulge)
            s[i], e[i + 1] = _turned(s[i], e[i + 1], cs, sn)
            bulge, s[i + 1] = _turned(0.0, s[i + 1], cs, sn)
            self._turn(self.v.T, i, cs, sn)
            cs, sn, s[i] = _givens(s[i], bulge)
            e[i + 1], s[i + 1] = _turned(e[i + 1], s[i + 1], cs, sn)
            if i < k - 1:
                bulge, e[i + 2] = _turned(0.0, e[i + 2], cs, sn)
            self._turn(self.u, i, cs, sn)

    @staticmethod
    def _turn(rows: Any, i: int, c: float, s: float) -> None:
        rows[i], rows[i + 1] = _turned(rows[i].copy(), rows[i + 1].copy(), c, s)

    def run(self) -> None:
        """Every element beside the diagonal done away with, from the last, and every singular
        value made positive."""
        left = _SWEEPS * len(self.s)
        for k in range(len(self.s) - 1, -1, -1):
            while k and (first := self._block(k)) != k:
                if left < 0:
                    raise Unsettled(f"no convergence after {_SWEEPS * len(self.s) + 1} steps")
                self._sweep(k, first)
                left -= 1
            if self.s[k] < 0.0:
                self.s[k] = -self.s[k]
                self.v[:, k] *= -1.0

    def _block(self, k: int) -> int:
        if abs(self.s[k]) < self.small:
            self._cleared(k)
        return self._split(k)


def _plain_shift(before: float, last: float, above: float, top: float) -> float:
    """The shift where the usual one would divide by nought."""
    b = fmuladd(before - last, before + last, above * above) / 2.0
    c = (last * above) * (last * above)
    shift = 0.0
    if b != 0.0 or c != 0.0:
        root = float(np.sqrt(fmuladd(b, b, c)))
        shift = c / (b - root if b < 0.0 else b + root)
    return fmuladd(top + last, top - last, shift)


def decompose_svd(matrix: Any) -> tuple[Any, Any, Any]:
    """``U``, ``S`` and ``V`` of ``matrix = U S V^T``, the largest singular value first.

    The matrix has at least as many rows as columns, and ``U`` has a column for every row.
    """
    v = np.array(matrix, dtype=np.float64)
    size = v.shape[1]
    u = np.eye(len(v))
    diagonal, beside = _bidiagonal(v, u)
    sweeps = _Sweeps(v[:size], u, diagonal, beside)
    sweeps.run()
    s, v = np.array(sweeps.s), sweeps.v
    for i in range(size - 1):
        k = i + int(np.argmax(s[i:]))
        if k != i:
            s[[i, k]] = s[[k, i]]
            v[:, [i, k]] = v[:, [k, i]]
            u[[i, k]] = u[[k, i]]
    return u.T, s, v
