"""The one loop of matrix arithmetic a compiler rounds two ways in a single run.

``sum += x[i] * y[i]`` written as a statement may be fused or not as the compiler likes, and on
arm64 clang likes both: a loop worth doing in vectors - because it also divides, say - is run
eight elements at a time with the products rounded and then added in order, and only what is
left over, fewer than eight, is fused. So is every sum over elements that lie next to each
other in memory: a row by a vector is added otherwise than a row by a column. The order of the
sum is never changed, so nothing but the last digit tells; but an eigenvector or the noise of
an inverse is told by the last digit.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contraction import accumulate, fmuladd

__all__ = ["accumulate_in_eights", "summed"]

#: How many elements one turn of the vector loop takes: four registers of two doubles.
_EIGHT = 8


def accumulate_in_eights(total: float, heads: Any, lasts: Any) -> float:
    """``total += heads[i] * lasts[i]`` in turn, as a loop done in vectors adds them: products
    rounded on their own for every whole eight, and fused into the sum for what remains."""
    whole = len(heads) // _EIGHT * _EIGHT
    if whole:
        products = heads[:whole] * lasts[:whole]
        total = float(np.add.accumulate(np.concatenate(([total], products)))[-1])
    return accumulate(total, heads[whole:], lasts[whole:]) if whole < len(heads) else total


def summed(total: Any, heads: Any, lasts: Any, adjacent: bool) -> Any:
    """``total += heads[k] * lasts[k]`` in turn where each ``total`` is many sums at once: a
    loop over ``k`` for every one of them, run in eights if the elements are ``adjacent``."""
    whole = len(heads) // _EIGHT * _EIGHT if adjacent else 0
    for k in range(whole):
        total = total + heads[k] * lasts[k]
    for k in range(whole, len(heads)):
        total = fmuladd(heads[k], lasts[k], total)
    return total
