"""A square matrix as ``L U``, by Crout's method with implicit partial pivoting.

The pivot is the row whose element is largest beside the largest of its own row, so a row
written in other units is not preferred for it. What each element has taken from it, and in
which order, is Crout's; it is taken a whole block at a time, which changes no element's sums.
:func:`decompose_lu_by_size` is Gauss's elimination, whose pivot is the largest element there is.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from ..contraction import fmuladd
from .loops import summed

__all__ = [
    "Factors",
    "Singular",
    "decompose_lu",
    "decompose_lu_by_size",
    "diagonal_product",
    "invert_lu",
    "solve_lu",
]

#: A sixteenth: the mantissa of a determinant is kept between it and one.
_SIXTEENTH = 0.0625
#: The most sixteens a determinant is moved by in either direction before it is let be.
_MOST_STEPS = 100


class Singular(np.linalg.LinAlgError):
    """The matrix has no inverse: a pivot was nought."""


class Factors(NamedTuple):
    """``L`` below the diagonal, its ones understood, and ``U`` on and above it; which row was
    swapped with each; the sign of those swaps; and how many pivots fell below the tolerance."""

    lu: Any
    swaps: list[int]
    sign: float
    zeros: int


def _pivot(column: Any, scale: Any) -> int:
    """The row to bring up: the last of the largest, each beside its own row's largest."""
    size = scale * np.abs(column)
    return len(size) - 1 - int(np.argmax(size[::-1]))


def decompose_lu(matrix: Any, tolerance: float) -> Factors:
    """``matrix`` decomposed, or :class:`Singular` raised at a pivot of nought."""
    lu = np.array(matrix, dtype=np.float64)
    largest = np.abs(lu).max(axis=1)
    scale = np.divide(1.0, largest, out=np.zeros(len(lu)), where=largest != 0.0)
    index, sign, zeros = [], 1.0, 0
    for j in range(len(lu)):
        chosen = j + _pivot(lu[j:, j], scale[j:])
        if chosen != j:
            lu[[chosen, j]] = lu[[j, chosen]]
            scale[chosen] = scale[j]
            sign = -sign
        index.append(chosen)
        pivot = float(lu[j, j])
        if pivot == 0.0:
            raise Singular("matrix is singular")
        zeros += abs(pivot) < tolerance
        lu[j + 1 :, j] *= 1.0 / pivot
        lu[j + 1 :, j + 1 :] = fmuladd(-lu[j + 1 :, j, None], lu[j, None, j + 1 :],
                                       lu[j + 1 :, j + 1 :])  # fmt: skip
    return Factors(lu, index, sign, zeros)


def decompose_lu_by_size(matrix: Any, tolerance: float) -> Factors:
    """``matrix`` decomposed with the first of the largest in each column for its pivot, whatever
    else its row holds, and each multiplier divided out rather than multiplied by a reciprocal.

    The last pivot may be nought: nothing is divided by it until something is solved.
    """
    lu = np.array(matrix, dtype=np.float64)
    last = len(lu) - 1
    index, sign, zeros = [], 1.0, 0
    for j in range(last):
        chosen = j + int(np.argmax(np.abs(lu[j:, j])))
        if chosen != j:
            lu[[chosen, j]] = lu[[j, chosen]]
            sign = -sign
        index.append(chosen)
        pivot = float(lu[j, j])
        if pivot == 0.0:
            raise Singular("matrix is singular")
        zeros += abs(pivot) < tolerance
        lu[j + 1 :, j] /= pivot
        lu[j + 1 :, j + 1 :] = fmuladd(-lu[j + 1 :, j, None], lu[j, None, j + 1 :],
                                       lu[j + 1 :, j + 1 :])  # fmt: skip
    return Factors(lu, [*index, last], sign, zeros)


def solve_lu(factors: Factors, right: Any) -> Any:
    """``x`` of ``A x = right``, for one right-hand side or for one in each column."""
    lu, x = factors.lu, np.array(right, dtype=np.float64)
    flat = x.reshape(len(x), -1)
    for i, chosen in enumerate(factors.swaps):
        if chosen != i:
            flat[[i, chosen]] = flat[[chosen, i]]
    alone = flat.shape[1] == 1
    first = int(np.argmax(flat[:, 0] != 0.0)) if alone else 0
    for i in range(first + 1, len(lu)):
        flat[i] = summed(flat[i], -lu[i, first:i], flat[first:i], alone)
    for i in range(len(lu) - 1, -1, -1):
        flat[i] = summed(flat[i], -lu[i, i + 1 :], flat[i + 1 :], alone) / lu[i, i]
    return x


def _upper_inverted(lu: Any) -> None:
    """``U`` made its own inverse, where it stands."""
    for k in range(len(lu)):
        lu[k, k] = 1.0 / lu[k, k]
        lu[:k, k] *= -lu[k, k]
        lu[:k, k + 1 :] = fmuladd(lu[k, None, k + 1 :], lu[:k, k, None], lu[:k, k + 1 :])
        lu[k, k + 1 :] *= lu[k, k]


def invert_lu(factors: Factors) -> Any:
    """The inverse from the factors: ``U``'s first, then ``X L = U^-1`` solved for it."""
    x = factors.lu.copy()
    _upper_inverted(x)
    for j in range(len(x) - 2, -1, -1):
        below = x[j + 1 :, j].copy()
        x[j + 1 :, j] = 0.0
        x[:, j] = -summed(np.zeros(len(x)), x[:, j + 1 :].T, below, True) + x[:, j]
    for j in range(len(x) - 1, -1, -1):
        chosen = factors.swaps[j]
        if chosen != j:
            x[:, [chosen, j]] = x[:, [j, chosen]]
    return x


def _shrunk(mantissa: float, exponent: float, steps: int) -> tuple[float, float, int]:
    """The mantissa divided by sixteen until it is under one, or the steps are used up."""
    while abs(mantissa) >= 1.0:
        mantissa, exponent, steps = mantissa * _SIXTEENTH, exponent + 4.0, steps + 1
        if steps > _MOST_STEPS:
            break
    return mantissa, exponent, steps


def _grown(mantissa: float, exponent: float, steps: int) -> tuple[float, float, int]:
    """The mantissa multiplied by sixteen until it is a sixteenth, or the steps are used up."""
    while abs(mantissa) < _SIXTEENTH:
        mantissa, exponent, steps = mantissa * 16.0, exponent - 4.0, steps + 1
        if steps > _MOST_STEPS:
            break
    return mantissa, exponent, steps


def diagonal_product(diagonal: Any, tolerance: float) -> tuple[float, float]:
    """The elements multiplied, as ``mantissa * 2**exponent`` so that nothing overflows; nought
    where one is no bigger than ``tolerance``.

    The steps each way are counted over the whole diagonal, not over each element: once they
    are used up an element still takes one, which is what leaves the product of two numbers
    near the smallest there are all but nothing, and is how the Handbook's routine goes.
    """
    mantissa, exponent, down, up = 1.0, 0.0, 0, 0
    for element in np.asarray(diagonal, dtype=np.float64).tolist():
        if abs(element) <= tolerance:
            return 0.0, 0.0
        mantissa, exponent, down = _shrunk(mantissa * element, exponent, down)
        mantissa, exponent, up = _grown(mantissa, exponent, up)
    return mantissa, exponent
