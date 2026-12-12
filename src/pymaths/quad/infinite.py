"""Integrals whose range has an infinite end: GSL's ``qagi``, ``qagiu`` and ``qagil``.

The range is folded onto ``(0, 1]`` by ``x = (1 - t) / t`` and integrated there as
:func:`~pymaths.quad.qags.qags` integrates, with the 15-point rule, whose nodes miss the end
the fold sends to infinity.
"""

from __future__ import annotations

from collections.abc import Callable

from .qags import Answer, qags
from .rules import qk15

__all__ = ["qagi", "qagil", "qagiu"]


def qagi(f: Callable[[float], float], epsabs: float, epsrel: float, limit: int = 1000) -> Answer:
    """The integral of ``f`` over the whole line."""

    def folded(t: float) -> float:
        x = (1 - t) / t
        return (f(x) + f(-x)) / t / t

    return qags(folded, 0.0, 1.0, epsabs, epsrel, limit, qk15)


def qagil(f: Callable[[float], float], b: float, epsabs: float, epsrel: float,
          limit: int = 1000) -> Answer:  # fmt: skip
    """The integral of ``f`` from minus infinity up to ``b``."""
    return qags(lambda t: f(b - (1 - t) / t) / t / t, 0.0, 1.0, epsabs, epsrel, limit, qk15)


def qagiu(f: Callable[[float], float], a: float, epsabs: float, epsrel: float,
          limit: int = 1000) -> Answer:  # fmt: skip
    """The integral of ``f`` from ``a`` up to infinity."""
    return qags(lambda t: f(a + (1 - t) / t) / t / t, 0.0, 1.0, epsabs, epsrel, limit, qk15)
