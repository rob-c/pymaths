"""``gsl_integration_qag``: adaptive integration with a chosen Gauss-Kronrod rule.

QUADPACK's ``dqage`` as GSL has it: the interval with the largest error is bisected until the
errors' sum is within ``max(epsabs, epsrel |I|)``, with no extrapolation - the rule for a
smooth or an oscillating integrand, where :func:`~pymaths.quad.qags.qags` is the one for an
integrand with a singularity. Every sum and every test is in GSL's order.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from .kronrod import DBL_EPSILON, Rule
from .qags import EMAXITER, EROUND, ESING, SUCCESS, _first, _too_small
from .rules import RULES
from .workspace import Workspace

__all__ = ["Integral", "qag"]

#: What a rule is: a function over an interval, to its estimate and the three figures beside it.
Kronrod = Callable[[Callable[[float], float], float, float], Rule]


class Integral(NamedTuple):
    """An integral as GSL hands it back, with how many intervals it was summed over."""

    value: float
    error: float
    status: int
    intervals: int


class _State:
    """The loop's running figures, as ``qag`` keeps them in locals."""

    def __init__(self, area: float, errsum: float) -> None:
        self.area, self.errsum = area, errsum
        self.round1 = self.round2 = 0
        self.error_type = SUCCESS
        self.tolerance = 0.0


def _halves(f: Callable[[float], float], ws: Workspace, s: _State, rule: Kronrod,
            iteration: int) -> tuple[float, float, float]:  # fmt: skip
    """The interval with the largest error in two, each half integrated and the sums moved on:
    the two halves' lower ends and the upper end, for the test that they are not too small."""
    a_i, b_i, r_i, e_i = ws.retrieve()
    middle = 0.5 * (a_i + b_i)
    area1, error1, _abs1, resasc1 = rule(f, a_i, middle)
    area2, error2, _abs2, resasc2 = rule(f, middle, b_i)
    area12, error12 = area1 + area2, error1 + error2
    s.errsum += error12 - e_i
    s.area += area12 - r_i
    if resasc1 != error1 and resasc2 != error2:
        s.round1 += abs(r_i - area12) <= 1.0e-5 * abs(area12) and error12 >= 0.99 * e_i
        s.round2 += iteration >= 10 and error12 > e_i
    ws.update(a_i, middle, area1, error1, middle, b_i, area2, error2)
    return a_i, middle, b_i


def _flagged(s: _State, ends: tuple[float, float, float]) -> None:
    """The error type, while the sum of errors is still past the tolerance."""
    if s.errsum <= s.tolerance:
        return
    if s.round1 >= 6 or s.round2 >= 20:
        s.error_type = EROUND
    if _too_small(*ends):
        s.error_type = ESING


def qag(f: Callable[[float], float], a: float, b: float, epsabs: float, epsrel: float,
        limit: int = 1000, key: int = 3) -> Integral:  # fmt: skip
    """The integral of ``f`` over ``[a, b]`` by the ``key``-th of GSL's rules, clamped to 1-6.

    A tolerance no double can reach is refused, as GSL refuses it.
    """
    if epsabs <= 0 and epsrel < 50 * DBL_EPSILON:
        raise ValueError("GSL's QAG cannot achieve that tolerance: with no absolute tolerance, "
                         "the relative one must be at least 50 times the double's epsilon")
    rule = RULES[min(max(int(key), 1), 6) - 1]
    ws = Workspace(limit, a, b)
    done, (result0, abserr0, _resabs, _resasc) = _first(
        f, a, b, epsabs, epsrel, limit, ws, rule, 50
    )
    if done is not None:
        return Integral(*done, 1)
    s = _State(result0, abserr0)
    iteration = 1
    while True:
        ends = _halves(f, ws, s, rule, iteration)
        s.tolerance = max(epsabs, epsrel * abs(s.area))
        _flagged(s, ends)
        iteration += 1
        if iteration >= limit or s.error_type or s.errsum <= s.tolerance:
            break
    status = SUCCESS if s.errsum <= s.tolerance else (s.error_type or EMAXITER)
    return Integral(ws.sum_results(), s.errsum, status, iteration)
