"""Rolke, Lopez and Conrad's limits: a profile likelihood over background and efficiency.

A count ``x`` is seen where a signal of efficiency ``e`` sits on a background ``b``, and the
two nuisances are known from side measurements - a sideband count, a Gaussian estimate, a
Monte Carlo efficiency. For each signal the nuisances are given the values that suit it best,
and the interval is where twice the log-likelihood is within a chi-square quantile of its
greatest (Nucl. Instrum. Meth. A551, 493). Seven models pair the measurements, numbered as
ROOT's ``TRolke`` numbers them.

The likelihood has no interval for some counts - none at all, or no background - and the
method extrapolates to those from the counts next to them. Every step is ROOT's, as is the
accuracy the searches stop at, because the limit is printed to more digits than that.
Arithmetic is NumPy's on single numbers: a logarithm of zero and a division by it are steps
on the way to an answer here, as they are in C++, not errors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..contraction import fmuladd
from ..tails import chisquare_quantile, log_gamma

__all__ = ["MODELS", "Rolke", "Setup", "cubic_roots"]

#: How near its ends a search's interval comes, as a part of the upper one, and its steps.
ACCURACY = 0.00001
STEPS = 1000

#: A lower limit under this is called none at all.
NEGLIGIBLE = 0.01

#: What stands for a background of zero in the models that divide by one.
NO_BACKGROUND = 0.00001

#: Half the logarithm of two pi, to the digits ROOT writes.
HALF_LOG_2PI = 0.9189385


@dataclass(frozen=True)
class Setup:
    """What was measured: ROOT's twelve parameters of a model, those it has not at zero."""

    model: int = 0
    #: The count observed, the sideband's count, and the events passing of ``m`` simulated.
    x: int = 0
    y: int = 0
    z: int = 0
    m: int = 0
    #: The background's estimate and its deviation, and a background that is known.
    bm: float = 0.0
    sdb: float = 0.0
    b: float = 0.0
    #: The efficiency's estimate and its deviation, and an efficiency that is known.
    em: float = 0.0
    sde: float = 0.0
    e: float = 0.0
    #: How many times the signal region the sideband is.
    tau: float = 0.0

    @property
    def background(self) -> float:
        """The background the measurements expect under the signal."""
        if self.model in (1, 2, 4):
            return float(np.float64(self.y) / self.tau)
        return self.bm if self.model in (3, 5) else self.b


def _fused(a: Any, b: Any, c: Any) -> Any:
    """``a * b + c``, rounded as ROOT's compiler rounds it on this machine."""
    return np.float64(fmuladd(float(a), float(b), float(c)))


def _products(first: tuple[Any, Any], second: tuple[Any, Any], *more: tuple[Any, Any]) -> Any:
    """A sum of products from left to right, each fused into the sum as the compiler does."""
    total = _fused(*first, second[0] * second[1])
    for product in more:
        total = _fused(*product, total)
    return total


def _log(value: Any) -> Any:
    """C's ``log``: minus infinity of zero, and not a number of anything less."""
    if value > 0:
        return np.float64(math.log(value))
    return np.float64(-math.inf if value == 0 else math.nan)


def _factorial(n: int) -> float:
    """The logarithm of ``n!``."""
    return log_gamma(n + 1.0)


def _counted(n: int, mean: Any) -> Any:
    """The log-likelihood of a Poisson count."""
    return _fused(n, _log(mean), -mean) - _factorial(n) if n > 0 else -mean


def _estimated(estimate: float, value: Any, variance: float) -> Any:
    """The log-likelihood of a Gaussian estimate, and nothing of one with no variance."""
    if variance <= 0:
        return np.float64(0.0)
    off = estimate - value
    return -HALF_LOG_2PI - _log(variance) / 2 - off * off / variance / 2


def _passed(z: int, m: int, e: Any) -> Any:
    """The log-likelihood of ``z`` events passing of ``m``."""
    if z == 0:
        return m * _log(1 - e)
    if z == m:
        return m * _log(e)
    chosen = _factorial(m), _factorial(m - z), _factorial(z)
    return _products((z, _log(e)), (m - z, _log(1 - e))) + chosen[0] - chosen[1] - chosen[2]


def cubic_roots(coefficients: tuple[Any, Any, Any, Any]) -> tuple[float, float, float]:
    """``TMath::RootsCubic``: the roots of a cubic, its constant coefficient first.

    Three real roots come in the order the cosines give them; of one real root and a complex
    pair, the real one is first, then the pair's real and imaginary parts.
    """
    r, s, t = (np.float64(one) / coefficients[3] for one in reversed(coefficients[:3]))
    third = (s - (r * r) / 3) / 3
    half = ((2 * r * r * r) / 27.0 - (r * s) / 3 + t) / 2
    cubed = third * third * third
    inside = _fused(half, half, cubed)
    if inside >= 0:
        return _one_real(half, np.sqrt(inside), r / 3)
    return _three_real(math.acos(-half / np.sqrt(-cubed)) / 3, 2 * np.sqrt(-third), r / 3)


def _one_real(half: Any, root: Any, shift: Any) -> tuple[float, float, float]:
    """Cardano's formula: one real root, and a pair's real and imaginary parts."""
    u, v = _cube_root(-half + root), _cube_root(-half - root)
    total = u + v
    return total - shift, -total / 2 - shift, ((u - v) * math.sqrt(3.0)) / 2


def _three_real(angle: float, size: Any, shift: Any) -> tuple[float, float, float]:
    """Vieta's formula: three real roots a third of a turn apart."""
    third = math.pi / 3
    return (
        size * math.cos(angle) - shift,
        -size * math.cos(third + angle) - shift,
        -size * math.cos(third - angle) - shift,
    )


def _cube_root(value: Any) -> Any:
    """A cube root as ROOT takes one, through the logarithm: zero's is zero."""
    return math.copysign(1.0, value) * math.exp(1.0 / 3.0 * _log(abs(value)))


class _Likelihood:
    """Twice the log-likelihood of a setup in which ``x`` and ``bm`` were observed."""

    def __init__(self, setup: Setup, x: int, bm: float) -> None:
        self.at = setup
        self.x, self.bm = x, bm
        #: The variances of the efficiency's estimate and of the background's.
        self.v, self.u = setup.sde * setup.sde, setup.sdb * setup.sdb

    def estimates(self) -> tuple[Any, Any]:
        """The background and the efficiency as measured."""
        raise NotImplementedError

    def suited(self, mu: Any) -> tuple[Any, Any]:
        """The background and the efficiency that make ``mu`` likeliest."""
        raise NotImplementedError

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        """``total`` and the log-likelihoods of the side measurements, added in ROOT's order."""
        raise NotImplementedError

    def best_signal(self) -> Any:
        """The signal of greatest likelihood, which may be negative."""
        b, e = self.estimates()
        return (self.x - b) / e

    def greatest(self) -> Any:
        return self.value(self.best_signal(), *self.estimates())

    def profile(self, mu: Any) -> Any:
        return self.value(mu, *self.suited(mu))

    def value(self, mu: Any, b: Any, e: Any) -> Any:
        return 2 * self.measured(_counted(self.x, _fused(e, mu, b)), b, e)


class _Sideband(_Likelihood):
    """The background counted in a sideband: what models 1, 2 and 4 have in common."""

    def level(self) -> Any:
        return np.float64(self.at.y) / self.at.tau

    def pooled(self) -> Any:
        """The background with no signal, when both counts measure it."""
        return np.float64(self.x + self.at.y) / (1 + self.at.tau)

    def sideband(self, b: Any) -> Any:
        return _counted(self.at.y, self.at.tau * b)


class _SidebandSimulated(_Sideband):
    """Model 1: a sideband, and the efficiency of simulated events."""

    def estimates(self) -> tuple[Any, Any]:
        return self.level(), np.float64(self.at.z) / self.at.m

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + self.sideband(b) + _passed(self.at.z, self.at.m, e)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        """The efficiency where the profiled likelihood is flat, found by halving."""
        if mu == 0:
            return self.pooled(), self.estimates()[1]
        m, z, tau = self.at.m, self.at.z, self.at.tau
        total = _fused(mu, tau, m)
        least = (total - np.sqrt(_fused(total, total, -(4 * mu * tau * z)))) / 2 / mu / tau
        low, high = np.maximum(1e-10, least + 1e-10), np.float64(1 - 1e-10)
        for _ in range(STEPS):
            e = (low + high) / 2.0
            rising = self._slope(e, mu) > 0
            if (high - low) < ACCURACY * (high if high < 0.5 else 1 - high) * high:
                break
            low, high = (e, high) if rising else (low, e)
        return self._background(e, mu), e

    def _pull(self, e: Any) -> Any:
        """How the simulation's likelihood rises with the efficiency."""
        return self.at.z / e - (self.at.m - self.at.z) / (1.0 - e)

    def _background(self, e: Any, mu: Any) -> Any:
        return self.at.y / (self.at.tau - self._pull(e) / mu)

    def _slope(self, e: Any, mu: Any) -> Any:
        """The gradient of the likelihood along the background that suits each efficiency."""
        x, y, z, m, tau = self.x, self.at.y, self.at.z, self.at.m, self.at.tau
        pull, b = self._pull(e), self._background(e, mu)
        bend = -1 * ((m - z) / ((1.0 - e) * (1.0 - e)) + z / (e * e))
        moved = (b * b * bend) / mu / y
        return (
            _products((mu + moved, x / _fused(e, mu, b) - 1), (y / b - tau, moved)) + pull
        )


class _SidebandEstimated(_Sideband):
    """Model 2: a sideband, and an estimate of the efficiency."""

    def estimates(self) -> tuple[Any, Any]:
        return self.level(), np.float64(self.at.em)

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + self.sideband(b) + _estimated(self.at.em, e, self.v)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        if mu == 0:
            return self.pooled(), np.float64(self.at.em)
        y, tau, em, v = self.at.y, self.at.tau, self.at.em, self.v
        e = cubic_roots(self._cubic(mu))[1]
        return (y / (tau + (em - e) / mu / v) if v > 0 else self.level()), e

    def _cubic(self, mu: Any) -> tuple[Any, Any, Any, Any]:
        """The cubic the efficiency solves, once the background is written in terms of it."""
        x, y, tau, em, v = float(self.x), float(self.at.y), self.at.tau, self.at.em, self.v
        square = mu * mu * v
        constant = _products(
            (x * mu * mu * v * v, tau), (x * em * mu, v),
            (-(y * mu * mu * v), v), (y * em * mu, v),
        )  # fmt: skip
        linear = _products(
            (-x * mu, v), (-(mu * mu * mu * v * v), tau), (-square, em),
            (em * mu * mu * v, tau), (em * em, mu), (-(y * mu), v),
        )  # fmt: skip
        return constant, linear, _products((mu * mu, v), (-(2 * em), mu), (-square, tau)), mu


class _BothEstimated(_Likelihood):
    """Model 3: estimates of the background and of the efficiency."""

    def estimates(self) -> tuple[Any, Any]:
        return np.float64(self.bm), np.float64(self.at.em)

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + _estimated(self.bm, b, self.u) + _estimated(self.at.em, e, self.v)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        bm, em, u, v = np.float64(self.bm), np.float64(self.at.em), self.u, self.v
        if mu == 0:
            off = bm - u
            return (off + np.sqrt(_products((off, off), (4 * self.x, u)))) / 2.0, em
        if v <= 0:
            return bm, em
        square, linear, constant = self._quadratic(mu)
        e = (-linear + np.sqrt(_fused(linear, linear, -(4 * square * constant)))) / 2 / square
        return bm - (u * (em - e)) / v / mu, e

    def _quadratic(self, mu: Any) -> tuple[Any, Any, Any]:
        """The quadratic the efficiency solves, its square's coefficient first."""
        x, bm, em, u, v = float(self.x), self.bm, self.at.em, self.u, self.v
        linear = _products(
            (mu * mu * mu * v, v), (mu * v, u), (-(mu * mu * v), em), (mu * v, bm), (-(2 * u), em)
        )
        constant = _products(
            (mu * mu * v * v, bm), (-(mu * v * u), em), (-(mu * v * bm), em),
            (u * em, em), (-(mu * mu * v * v), x),
        )  # fmt: skip
        return _fused(mu * mu, v, u), linear, constant


class _SidebandKnown(_Sideband):
    """Model 4: a sideband, and an efficiency that is known, divided out at the end."""

    def estimates(self) -> tuple[Any, Any]:
        return self.level(), np.float64(1.0)

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + self.sideband(b)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        if mu == 0:
            return self.pooled(), 1.0
        y, both = self.at.y, 1 + self.at.tau
        left = _fused(-both, mu, self.x + y)
        return (left + np.sqrt(_products((left, left), (4 * both * y, mu)))) / 2 / both, 1.0


class _EstimatedKnown(_Likelihood):
    """Model 5: an estimate of the background, and an efficiency that is known."""

    def estimates(self) -> tuple[Any, Any]:
        return np.float64(self.bm), np.float64(1.0)

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + _estimated(self.bm, b, self.u)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        off = self.bm - self.u - np.float64(mu)
        rest = _products((mu, self.u), (-mu, self.bm), (-self.u, self.x))
        return (off + np.sqrt(_fused(off, off, -(4 * rest)))) / 2, 1.0


class _KnownSimulated(_Likelihood):
    """Model 6: a background that is known, and the efficiency of simulated events."""

    def estimates(self) -> tuple[Any, Any]:
        return np.float64(self.at.b), np.float64(self.at.z) / self.at.m

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + _passed(self.at.z, self.at.m, e)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        b, e = self.estimates()
        if mu == 0:
            return b, e
        x, z, m = float(self.x), float(self.at.z), float(self.at.m)
        square = _products((mu, b), (-mu, x), (-mu, mu), (-mu, m))
        linear = _products((mu, x), (-mu, b), (mu, z), (-m, b))
        return b, cubic_roots((b * z, linear, square, mu * mu))[1]


class _KnownEstimated(_Likelihood):
    """Model 7: a background that is known, and an estimate of the efficiency."""

    def estimates(self) -> tuple[Any, Any]:
        return np.float64(self.at.b), np.float64(self.at.em)

    def measured(self, total: Any, b: Any, e: Any) -> Any:
        return total + _estimated(self.at.em, e, self.v)

    def suited(self, mu: Any) -> tuple[Any, Any]:
        b, em = self.estimates()
        if mu == 0:
            return b, em
        v = self.v
        off = _fused(-(mu * mu), v, _fused(mu, em, -b))
        rest = _products((self.x * mu, v), (-(mu * b), v), (b, em))
        return b, (-off - np.sqrt(_fused(off, off, 4 * mu * rest))) / (-mu) / 2


#: The models by ROOT's numbers.
MODELS: dict[int, type[_Likelihood]] = {
    1: _SidebandSimulated,
    2: _SidebandEstimated,
    3: _BothEstimated,
    4: _SidebandKnown,
    5: _EstimatedKnown,
    6: _KnownSimulated,
    7: _KnownEstimated,
}


@dataclass(frozen=True)
class Rolke:
    """The limits of setups at one confidence level.

    ``bounding`` holds the signal at zero or more when the greatest likelihood is sought.
    Without it a count far below the background has no upper limit, and the limit given is
    that of the next count that has one.
    """

    level: float = 0.9
    bounding: bool = False

    def limits(self, setup: Setup) -> tuple[float, float]:
        """The lower and upper limits of a setup."""
        if setup.model not in MODELS:
            raise ValueError(f"Rolke's models are numbered 1 to 7, and {setup.model} is not one.")
        with np.errstate(all="ignore"):
            lower, upper = self._interval(setup, setup.x, setup.bm)
            while not (upper > 0 or self.bounding):
                setup = replace(setup, x=setup.x + 1)
                lower, upper = self._interval(setup, setup.x, setup.bm)
        return float(lower), float(upper)

    def _interval(self, setup: Setup, x: int, bm: float) -> tuple[Any, Any]:
        """One count's limits: searched for, or extrapolated where there is nothing to search.

        A known efficiency divides the result here, and so twice over in an extrapolation
        whose neighbours' limits it has divided already - as it does in ROOT.
        """
        if setup.model not in (3, 5):
            bm = setup.y
        if setup.model not in (1, 2, 4) and bm == 0:
            bm = NO_BACKGROUND
        if x == 0:
            lower, upper = self._extrapolated(setup, bm)
        else:
            lower, upper = self._searched(MODELS[setup.model](setup, x, bm))
        if setup.model in (4, 5):
            lower, upper = lower / np.float64(setup.e), upper / np.float64(setup.e)
        return max(lower, 0.0), upper

    def _extrapolated(self, setup: Setup, bm: float) -> tuple[Any, Any]:
        """Nothing observed: the line through the upper limits of one event and of two."""
        one = self._interval(setup, 1, bm)[1]
        two = self._interval(setup, 2, bm)[1]
        if bm > 0:
            return 0.0, max(one - (two - one), 0.0)
        # Nothing in the sideband either, which ROOT extrapolates to along both counts. The
        # sideband it steps is not the one its models read, so that step changes nothing.
        return 0.0, max(3 * one - one - two, 0.0)

    def _searched(self, likelihood: _Likelihood) -> tuple[Any, Any]:
        """Where the likelihood crosses its greatest value less the chi-square quantile."""
        lower: Any = np.float64(0.0)
        best, none = likelihood.best_signal(), likelihood.profile(0.0)
        greatest = none if self.bounding and best < 0 else likelihood.greatest()
        target = greatest - chisquare_quantile(self.level, 1)
        if not none > target:
            lower = _crossing(likelihood, target, (0.0, none), (best, greatest), NEGLIGIBLE)
            if lower is None:
                return 0.0, 0.0
        low = (best, greatest) if best > 0 else (0.0, none)
        return lower, _crossing(likelihood, target, low, _beyond(likelihood, target, low))


#: A signal, and the likelihood of it.
Point = tuple[Any, Any]


def _beyond(likelihood: _Likelihood, target: Any, low: Point) -> Point:
    """A signal past the upper limit: one more than ``low``, or where a line through them goes."""
    test = low[0] + 1
    value = likelihood.profile(test)
    if value < target:
        return test, value
    slope = (value - low[1]) / (test - low[0])
    high = test + (target - value) / slope
    return high, likelihood.profile(high)


def _crossing(
    likelihood: _Likelihood, target: Any, low: Point, high: Point, floor: float = -math.inf
) -> Any:
    """Where the likelihood crosses ``target`` between two signals, or ``None`` under ``floor``.

    Each step goes where a straight line would cross, but never nearer an end than a fifth of
    the way. The end moved is the one on the same side of ``target``, which for a likelihood
    that rises to ``high`` is the one above it.
    """
    rising = high[1] > low[1]
    middle = low[0]
    for _ in range(STEPS):
        part = min(max((target - high[1]) / (low[1] - high[1]), 0.2), 0.8)
        middle = _products((part, low[0]), (1 - part, high[0]))
        if middle < floor:
            return None
        value = likelihood.profile(middle)
        if (value > target) if rising else (value < target):
            high = middle, value
        else:
            low = middle, value
        if (high[0] - low[0]) < ACCURACY * high[0]:
            break
    return middle
