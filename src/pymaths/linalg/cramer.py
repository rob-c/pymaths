"""Small matrices inverted by Cramer's rule: every minor once, and one division.

Nothing is pivoted, so of a matrix near to singular the answer is poor - and it is the poor
answer that has to be the same one. Each minor is expanded along its first row, its first two
products taken together and the rest added in turn.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contraction import fmuladd

__all__ = ["LARGEST", "invert_cramer"]

#: The most rows the rule is worth using for: beyond it a decomposition is quicker.
LARGEST = 6


class _Minors:
    """The determinants of a matrix's square parts, each worked out the first time it is asked."""

    def __init__(self, matrix: Any) -> None:
        self._m: list[list[float]] = matrix.tolist()
        self._known: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}

    def __call__(self, rows: tuple[int, ...], columns: tuple[int, ...]) -> float:
        if len(rows) == 1:
            return self._m[rows[0]][columns[0]]
        found = self._known.get((rows, columns))
        if found is None:
            found = self._known[rows, columns] = self._expanded(rows, columns)
        return found

    def _expanded(self, rows: tuple[int, ...], columns: tuple[int, ...]) -> float:
        """Along the first row, the signs alternating."""
        first, below = self._m[rows[0]], rows[1:]
        parts = [self(below, columns[:k] + columns[k + 1 :]) for k in range(len(columns))]
        total = fmuladd(first[columns[0]], parts[0], -(first[columns[1]] * parts[1]))
        for k in range(2, len(columns)):
            element = first[columns[k]]
            total = fmuladd(-element if k % 2 else element, parts[k], total)
        return total


def _of_two(m: Any) -> tuple[Any, float]:
    """Two by two: the elements changed about."""
    (a, b), (c, d) = m.tolist()
    det = fmuladd(a, d, -(c * b))
    if det == 0:
        return None, det
    s = 1.0 / det
    return np.array([[s * d, b * -s], [c * -s, s * a]]), det


#: For each element of a three by three matrix's cofactors, the four elements it is made of.
_COFACTORS = (
    (4, 8, 5, 7), (5, 6, 3, 8), (3, 7, 4, 6), (7, 2, 8, 1), (8, 0, 6, 2), (6, 1, 7, 0),
    (1, 5, 2, 4), (2, 3, 0, 5), (0, 4, 1, 3),
)  # fmt: skip


def _of_three(m: Any) -> tuple[Any, float | None]:
    """Three by three: the determinant from the cofactors beside the first column's largest."""
    p = m.ravel().tolist()
    c = [fmuladd(p[i], p[j], -(p[k] * p[q])) for i, j, k, q in _COFACTORS]
    top, middle, last = abs(p[0]), abs(p[3]), abs(p[6])
    if last >= max(top, middle):
        pivot, det = p[6], fmuladd(c[5], c[1], -(c[4] * c[2]))
    elif top >= middle:
        pivot, det = p[0], fmuladd(c[4], c[8], -(c[5] * c[7]))
    else:
        pivot, det = p[3], fmuladd(c[2], c[7], -(c[1] * c[8]))
    if det == 0 or pivot == 0:
        return None, None
    s = pivot / det
    return s * np.array(c).reshape(3, 3).T, 1.0 / s


def _of_more(m: Any) -> tuple[Any, float]:
    """Four to six: every minor one row and one column short, over the determinant."""
    n, minor = len(m), _Minors(m)
    every = tuple(range(n))
    det = minor(every, every)
    if det == 0:
        return None, det
    over = 1.0 / det
    short = [every[:k] + every[k + 1 :] for k in every]
    inverse = [
        [minor(short[j], short[i]) * (-over if (i + j) % 2 else over) for j in every]
        for i in every
    ]
    return np.array(inverse), det


def invert_cramer(matrix: Any) -> tuple[Any, float | None]:
    """The inverse of a matrix of two to :data:`LARGEST` rows, and its determinant; of one that
    has no inverse ``None``, and the determinant found - which of three rows is not asked for."""
    m = np.asarray(matrix, dtype=np.float64)
    if len(m) == 3:
        return _of_three(m)
    return _of_two(m) if len(m) == 2 else _of_more(m)
