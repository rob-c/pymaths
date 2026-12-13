"""Products of matrices, each element's terms added in order from nought.

A library multiplies matrices in blocks, and quicker, and its sums are in another order: the
same product but for the rounding - which is all there is off the diagonal of ``A^-1 A``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .loops import summed

__all__ = ["multiply"]


def multiply(left: Any, right: Any, adjacent: bool = False) -> Any:
    """``left @ right``, for a matrix and a matrix or a matrix and a vector.

    ``adjacent`` says that a column of ``right`` lies in memory as a row of ``left`` does, one
    element next to another: so a vector does, and a matrix that is another's transpose.
    """
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    columns = right[:, None] if right.ndim == 1 else right
    total = np.zeros((len(left), columns.shape[1]))
    total = summed(total, left.T[:, :, None], columns[:, None], adjacent or right.ndim == 1)
    return total.reshape(len(left), *right.shape[1:])
