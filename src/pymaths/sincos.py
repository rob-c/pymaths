"""The sine and the cosine of one angle, as a compiled programme that wants both has them.

A compiler that sees both asked for of one angle makes one call of it. On Linux that is
``sincos``, whose two answers are ``sin``'s and ``cos``'s own. On a Mac it is
``__sincos_stret``, whose sine differs from ``sin``'s in the last digit for about one angle in
five hundred - so a rotation's matrix, or a direction, is ROOT's to the last bit there only
when the pair is asked for as a pair.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable
from typing import Any

__all__ = ["sincos"]


class _Pair(ctypes.Structure):
    """What Apple's function returns, in two registers."""

    _fields_ = (("sine", ctypes.c_double), ("cosine", ctypes.c_double))


def _apart(angle: float) -> tuple[float, float]:
    """Both asked for one at a time."""
    return math.sin(angle), math.cos(angle)


def _together(library: Any) -> Callable[[float], tuple[float, float]]:
    """The pair by the C library's own function for it, or one at a time where it has none."""
    found = getattr(library, "__sincos_stret", None)
    if found is None:
        return _apart
    found.restype = _Pair
    found.argtypes = [ctypes.c_double]

    def both(angle: float) -> tuple[float, float]:
        pair = found(angle)
        return pair.sine, pair.cosine

    return both


#: The sine and the cosine of an angle, in that order.
sincos: Callable[[float], tuple[float, float]] = _together(ctypes.CDLL(None))
