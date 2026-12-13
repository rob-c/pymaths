"""Cholesky's decomposition ``A = U^T U`` of a symmetric matrix that is positive definite, and
what is solved with it, term by term in the order of ROOT's loops.

The sums run down columns, whose elements are apart in memory, and are fused; only a vector
solved for backwards meets rows, and is summed in eights.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .loops import summed
from .lu import Singular

__all__ = ["decompose_cholesky", "invert_cholesky", "solve_cholesky"]


def decompose_cholesky(matrix: Any) -> Any:
    """``U``, by columns; :class:`~.lu.Singular` where a pivot is not over nought."""
    upper = np.array(matrix, dtype=np.float64)
    for at in range(len(upper)):
        above = upper[:at, at].copy()
        rest = summed(upper[at, at:], -above, upper[:at, at:], adjacent=False)
        if not rest[0] > 0:
            raise Singular("matrix not positive definite")
        pivot = np.sqrt(rest[0])
        upper[at, at:] = rest * (1.0 / pivot)
        upper[at, at] = pivot
    return np.triu(upper)


def solve_cholesky(upper: Any, right: Any) -> Any:
    """``x`` of ``U^T U x = right``, a vector or the columns of a matrix."""
    made = np.array(right, dtype=np.float64)
    for at in range(len(upper)):
        made[at] = summed(made[at], -upper[:at, at], made[:at], adjacent=False) / upper[at, at]
    for at in reversed(range(len(upper))):
        after = slice(at + 1, None)
        rest = summed(made[at], -upper[at, after], made[after], adjacent=made.ndim == 1)
        made[at] = rest / upper[at, at]
    return made


def invert_cholesky(upper: Any) -> Any:
    """The inverse of ``U^T U``, a column of it solved for at a time."""
    return solve_cholesky(upper, np.eye(len(upper)))
