"""Goodness of fit by the Anderson-Darling and the Kolmogorov-Smirnov tests.

One sample is tested against a distribution from its cumulative probabilities, two samples
against each other from the samples themselves - or from two binned counts, a bin being that
many observations at its centre. The statistics are Lewis's (1961) and, for two samples,
Scholz and Stephens' (1987); the probabilities are Marsaglia and Marsaglia's (2004) fit of the
one-sample limit and Scholz's simulated quantiles of the two-sample one.

    >>> from pymaths.goodness import anderson_darling, anderson_darling_p
    >>> a2 = anderson_darling([0.1, 0.35, 0.6, 0.85])
    >>> 0.9 < anderson_darling_p(a2) < 1.0
    True
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "anderson_darling",
    "anderson_darling_binned",
    "anderson_darling_p",
    "anderson_darling_two",
    "anderson_darling_two_p",
    "kolmogorov_distance",
    "standard_deviation_of_two",
]

#: Euler's constant, the limit ``h`` takes less its logarithm.
EULER = 0.5772156649015328606065120900824024

#: From this many observations on, the harmonic sums of the variance are their limits.
MANY = 2000

#: Scholz's simulated quantiles of the standardised two-sample statistic.
TWO_SAMPLE_QUANTILES = (
    -1.1954, -1.1786, -1.166, -1.1407, -1.1253, -1.0777, -1.0489, -0.9978, -0.9417, -0.8981,
    -0.8598, -0.7258, -0.5966, -0.4572, -0.2966, -0.1009, 0.1571, 0.5357, 1.2255, 1.5262,
    1.9633, 2.7314, 3.7825, 4.1241, 4.6044, 5.409, 6.4954, 6.8279, 7.2755, 8.1885, 9.3061,
    9.6132, 10.0989, 10.8825, 11.8537,
)

#: The probability below each of :data:`TWO_SAMPLE_QUANTILES`.
TWO_SAMPLE_LEVELS = (
    0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3,
    0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.925, 0.95, 0.975, 0.99, 0.9925, 0.995, 0.9975, 0.999,
    0.99925, 0.9995, 0.99975, 0.9999, 0.999925, 0.99995, 0.999975, 0.99999,
)


def anderson_darling(cumulative: Sequence[float]) -> float:
    """``A**2`` of one sample, from its cumulative probabilities in increasing order.

    A probability of zero or one - an observation the distribution does not allow - makes the
    statistic infinite or not a number, and it is left so for the caller to see.
    """
    n = len(cumulative)
    total = 0.0
    for i, w in enumerate(cumulative):
        total += (2 * (i + 1) - 1) * _log(w) + (2 * (n - (i + 1)) + 1) * _log(1 - w)
    return total / -n - n


def _log(x: float) -> float:
    """The logarithm as C has it: minus infinity at zero and not a number below."""
    if x > 0:
        return math.log(x)
    return -math.inf if x == 0 else math.nan


def anderson_darling_p(a2: float) -> float:
    """The probability of a one-sample ``A**2`` above ``a2``, in the limit of a large sample."""
    if a2 <= 0.0:
        return 0.0
    if a2 < 2.0:
        series = 2.00012 + (
            0.247105 - (0.0649821 - (0.0347962 - (0.011672 - 0.00168691 * a2) * a2) * a2) * a2
        ) * a2
        return 1.0 - math.pow(a2, -0.5) * math.exp(-1.2337141 / a2) * series
    series = 1.0776 - (
        2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * a2) * a2) * a2) * a2
    ) * a2
    return 1.0 - math.exp(-1.0 * math.exp(series))


def kolmogorov_distance(cumulative: Sequence[float]) -> float:
    """The largest distance between a sample's own cumulative steps and the distribution's."""
    n = len(cumulative)
    below = furthest = 0.0
    for i, f in enumerate(cumulative):
        above = (i + 1.0) / n
        furthest = max(furthest, abs(above - f), abs(below - f))
        below = above
    return furthest


def _harmonics(total: float) -> tuple[float, float]:
    """Scholz and Stephens' ``h`` and ``g``: the harmonic sum, and the double sum of products."""
    if total >= MANY:
        return math.log(total - 1) + EULER, math.pi * math.pi / 6.0
    inverse = 1.0 / np.arange(1, int(total), dtype=np.float64)
    h = float(np.add.accumulate(inverse)[-1])
    g = 0.0
    for i in range(1, len(inverse)):
        row = inverse[-i] * inverse[i:]
        row[0] += g
        g = float(np.add.accumulate(row)[-1])
    return h, g


def standard_deviation_of_two(sizes: tuple[int, int], total: float) -> float:
    """The standard deviation of the two-sample statistic, for samples of these ``sizes``."""
    k, k2 = 2.0, 4.0
    inverse = 1.0 / sizes[0] + 1.0 / sizes[1]
    h, g = _harmonics(total)
    a = (4 * g - 6) * k + (10 - 6 * g) * inverse - 4 * g + 6
    b = (2 * g - 4) * k2 + 8 * h * k + (2 * g - 14 * h - 4) * inverse - 8 * h + 4 * g - 6
    c = (6 * h + 2 * g - 2) * k2 + (4 * h - 4 * g + 6) * k + (2 * h - 6) * inverse + 4 * h
    d = (2 * h + 6) * k2 - 4 * h * k
    variance = a * math.pow(total, 3) + b * math.pow(total, 2) + c * total + d
    return math.sqrt(variance / ((total - 1) * (total - 2) * (total - 3)))


def _standardised(a2: float, sizes: tuple[int, int], total: float) -> float:
    """The statistic less its mean, in standard deviations."""
    return (a2 - 1) / standard_deviation_of_two(sizes, total)


def anderson_darling_two(first: Any, second: Any) -> float:
    """The standardised two-sample statistic of two samples in increasing order."""
    samples = [np.asarray(each, dtype=np.float64) for each in (first, second)]
    values, shared = np.unique(np.concatenate(samples), return_counts=True)
    size = len(samples[0]) + len(samples[1])
    below = np.cumsum(shared)[:-1].astype(np.float64)
    a2 = 0.0
    for own in samples:
        seen = np.searchsorted(own, values[:-1], side="right").astype(np.float64)
        apart = size * seen - len(own) * below
        terms = shared[:-1] * apart * apart / (below * (size - below))
        a2 += float(np.add.accumulate(terms)[-1]) / len(own)
    return _standardised(a2 / size, (len(samples[0]), len(samples[1])), size)


def anderson_darling_binned(first: tuple[Any, Any], second: tuple[Any, Any]) -> float:
    """The same statistic of two binned counts, each given as its bins' centres and contents.

    Bins that hold nothing must be left out: they are not observations.
    """
    places = np.concatenate([np.asarray(each[0], dtype=np.float64) for each in (first, second)])
    counts = [np.asarray(each[1], dtype=np.float64) for each in (first, second)]
    totals = [float(np.add.accumulate(each)[-1]) for each in counts]
    everything = totals[0] + totals[1]
    sums = [0.0, 0.0]
    both = spread = 0.0
    order = np.argsort(places, kind="stable").tolist()
    at = 0
    while at < len(order):
        x, here = places[order[at]], 0.0
        while at < len(order) and places[order[at]] == x:
            side = int(order[at] >= len(counts[0]))
            value = float(counts[side][order[at] - side * len(counts[0])])
            sums[side] += value
            both += value
            here += value
            at += 1
        if at < len(order):
            one, other = (everything * sums[i] - totals[i] * both for i in (0, 1))
            share = one * one / totals[0] + other * other / totals[1]
            spread += here * share / (both * (everything - both))
    return _standardised(spread / everything, (int(totals[0]), int(totals[1])), everything)


def anderson_darling_two_p(statistic: float) -> float:
    """The probability of a standardised two-sample statistic above ``statistic``.

    Interpolated between Scholz's quantiles in the logit of the probability, and extrapolated
    along the last two beyond either end.
    """
    at = min(max(bisect_left(TWO_SAMPLE_QUANTILES, statistic) - 1, 0),
             len(TWO_SAMPLE_QUANTILES) - 2)
    (x1, x2), (y1, y2) = (
        TWO_SAMPLE_QUANTILES[at : at + 2],
        [_logit(1.0 - level) for level in TWO_SAMPLE_LEVELS[at : at + 2]],
    )
    odds = math.exp((y1 - y2) * (statistic - x2) / (x1 - x2) + y2)
    return odds / (1.0 + odds)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))
