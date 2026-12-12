"""GSL's three Monte Carlo integrators over a box: plain, MISER and VEGAS.

``gsl_monte_plain_integrate`` averages the integrand at random points;
``gsl_monte_miser_integrate`` is Press and Farrar's recursive stratified sampling, which
spends its points where a trial sample found the most variance; and
``gsl_monte_vegas_integrate`` is Lepage's importance sampling on a grid refined at each
iteration. Each draws from :class:`Uniforms`, GSL's default generator with its default seed,
number for number, so an integral is the one GSL finds and not merely one near it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

__all__ = ["DEFAULT_SEED", "Miser", "Uniforms", "Vegas", "plain"]

#: The seed ``gsl_rng_mt19937`` takes for GSL's own default seed of zero.
DEFAULT_SEED = 4357

#: How many numbers are drawn from the generator at once: which numbers they are is the same.
_BLOCK = 4096

#: What an integrator is handed: a function of one point, given as a list of coordinates.
Integrand = Callable[[list[float]], float]

#: What an integrator answers: the integral over the box, and its standard error.
Estimate = tuple[float, float]


class Uniforms:
    """``gsl_rng_mt19937``: the Mersenne twister, as numbers in ``[0, 1)`` of 32 bits each."""

    def __init__(self, seed: int = 0) -> None:
        self._bits: Any = np.random.RandomState(int(seed) or DEFAULT_SEED)
        self._drawn = self._stream()

    def _stream(self) -> Iterator[int]:
        while True:
            yield from self._bits.randint(0, 2**32, size=_BLOCK, dtype=np.uint32).tolist()

    def uniform(self) -> float:
        """``gsl_rng_uniform``: the next number, which may be zero."""
        return next(self._drawn) / 4294967296.0

    def uniform_pos(self) -> float:
        """``gsl_rng_uniform_pos``: the next number that is not zero."""
        while True:
            found = self.uniform()
            if found:
                return found

    def uniform_int(self, n: int) -> int:
        """``gsl_rng_uniform_int``: an integer below ``n``, with no remainder's bias."""
        scale = 0xFFFFFFFF // n
        while True:
            found = next(self._drawn) // scale
            if found < n:
                return found


def _volume(low: Sequence[float], high: Sequence[float]) -> float:
    """The box's volume, refused where an upper end is not above its lower one."""
    volume = 1.0
    for lower, upper in zip(low, high, strict=True):
        if upper <= lower:
            raise ValueError("GSL's Monte Carlo integrators need each upper limit of the box to "
                             "be greater than its lower one")
        volume *= upper - lower
    return volume


class _Moments:
    """A running mean and sum of squared deviations, by GSL's recurrence."""

    __slots__ = ("count", "mean", "squares")

    def __init__(self) -> None:
        self.count, self.mean, self.squares = 0, 0.0, 0.0

    def add(self, value: float) -> None:
        d = value - self.mean
        n = self.count
        self.mean += d / (n + 1.0)
        self.squares += d * d * (n / (n + 1.0))
        self.count = n + 1

    def estimate(self, volume: float) -> Estimate:
        calls = self.count
        if calls < 2:
            return volume * self.mean, math.inf
        return volume * self.mean, volume * math.sqrt(self.squares / (calls * (calls - 1.0)))


def plain(f: Integrand, low: Sequence[float], high: Sequence[float], calls: int,
          rng: Uniforms) -> Estimate:  # fmt: skip
    """``gsl_monte_plain_integrate``: the integrand's mean over ``calls`` random points."""
    volume = _volume(low, high)
    widths = [(lower, upper - lower) for lower, upper in zip(low, high, strict=True)]
    found = _Moments()
    for _ in range(calls):
        found.add(f([lower + rng.uniform_pos() * width for lower, width in widths]))
    return found.estimate(volume)


class _Side:
    """One half of the box along one axis: what a trial sample found there."""

    __slots__ = ("hits", "squares", "total")

    def __init__(self) -> None:
        self.hits, self.total, self.squares = 0, 0.0, 0.0

    def add(self, value: float) -> None:
        self.total += value
        self.squares += value * value
        self.hits += 1

    def sigma(self, share: float) -> float:
        """GSL's spread for the half that is ``share`` of the volume; -1 where nothing fell.

        The sum is divided by its count first and the mean's square by the count again, which
        is GSL's own arithmetic: what is compared are these numbers, not textbook variances.
        """
        if not self.hits:
            return -1.0
        mean = self.total / self.hits
        return math.sqrt(self.squares - mean * mean / self.hits) * (share / self.hits)


@dataclass
class Miser:
    """``gsl_monte_miser_integrate`` with the parameters GSL's ``params`` structure holds."""

    estimate_frac: float = 0.1
    min_calls: int = 0
    min_calls_per_bisection: int = 0
    alpha: float = 2.0
    dither: float = 0.0

    def integrate(self, f: Integrand, low: Sequence[float], high: Sequence[float], calls: int,
                  rng: Uniforms) -> Estimate:  # fmt: skip
        """The integral over the box; zero in either call count means GSL's own default."""
        if self.alpha < 0:
            raise ValueError("MISER's alpha must not be negative")
        least = self.min_calls or 16 * len(low)
        each = self.min_calls_per_bisection or 32 * least
        return self._divided(f, (list(low), list(high)), calls, rng, (least, each))

    def _divided(self, f: Integrand, box: tuple[list[float], list[float]], calls: int,
                 rng: Uniforms, least: tuple[int, int]) -> Estimate:  # fmt: skip
        """One region: sampled plainly when few calls are left, or cut in two and each half done."""
        low, high = box
        if calls < least[1]:
            return plain(f, low, high, calls, rng)
        trial = int(max(least[0], calls * self.estimate_frac))
        if trial < 4 * len(low):
            raise ValueError("MISER has too few calls to sample every half of the box: raise the "
                             "number of calls, or min_calls")
        middle = [self._cut(lower, upper, rng) for lower, upper in zip(low, high, strict=True)]
        axis, left, right = self._best(_trial(f, (low, middle, high), trial, rng), rng)
        share = abs((middle[axis] - low[axis]) / (high[axis] - low[axis]))
        a, b = share * left, (1 - share) * right
        spare = calls - trial - 2 * least[0]
        upper, lower = list(high), list(low)
        upper[axis] = lower[axis] = middle[axis]
        below = self._divided(f, (low, upper), int(least[0] + spare * a / (a + b)), rng, least)
        above = self._divided(f, (lower, high), int(least[0] + spare * b / (a + b)), rng, least)
        return below[0] + above[0], math.sqrt(below[1] * below[1] + above[1] * above[1])

    def _cut(self, lower: float, upper: float, rng: Uniforms) -> float:
        """Where a region is cut along one axis: its middle, moved either way by the dither."""
        s = self.dither if rng.uniform() - 0.5 >= 0.0 else -self.dither
        return (0.5 + s) * lower + (0.5 - s) * upper

    def _best(self, sigmas: list[tuple[float, float]], rng: Uniforms) -> tuple[int, float, float]:
        """The axis whose two halves vary least together, and each half's weight in the calls."""
        beta = 2.0 / (1.0 + self.alpha)
        least, axis, weights = math.inf, -1, (1.0, 1.0)
        for at, pair in enumerate(sigmas):
            if min(pair) < 0:
                raise ValueError("MISER found no points in one half of the box")
            left, right = math.pow(pair[0], beta), math.pow(pair[1], beta)
            if left + right <= least:
                least, axis = left + right, at
                weights = (left, right) if left or right else (1.0, 1.0)
        if axis < 0:
            axis = rng.uniform_int(len(sigmas))
        return (axis, *weights)


def _trial(f: Integrand, box: tuple[list[float], list[float], list[float]], calls: int,
           rng: Uniforms) -> list[tuple[float, float]]:  # fmt: skip
    """``estimate_corrmc``: the spread below and above the cut on each axis, from ``calls`` points.

    The points take the axes in turn and fall above the cut, then below it, on their own one,
    so that every half is sampled.
    """
    low, middle, high = box
    dim = len(low)
    sides = [(_Side(), _Side()) for _ in low]
    for n in range(calls):
        own = (n // 2) % dim
        ends = [(lower, upper - lower) for lower, upper in zip(low, high, strict=True)]
        ends[own] = (
            (low[own], middle[own] - low[own]) if n % 2 else (middle[own], high[own] - middle[own])
        )
        point = [lower + rng.uniform_pos() * width for lower, width in ends]
        value = f(point)
        for at, x in enumerate(point):
            sides[at][x > middle[at]].add(value)
    volume = _volume(low, high)
    found = []
    for at, (left, right) in enumerate(sides):
        share = (middle[at] - low[at]) / (high[at] - low[at])
        found.append((left.sigma(share * volume), right.sigma((1 - share) * volume)))
    return found


#: ``GSL_VEGAS_MODE_...``: sample by importance, by importance alone, or by strata.
IMPORTANCE, IMPORTANCE_ONLY, STRATIFIED = 1, 0, -1

#: GSL's ``BINS_MAX``: the most bins VEGAS divides an axis into.
BINS_MAX = 50


@dataclass
class Vegas:
    """``gsl_monte_vegas_integrate``: the parameters of GSL's ``params``, and its running state.

    The state outlives a call as GSL's does: with :attr:`stage` at 1, where a call leaves it,
    the next one starts from the grid the last refined.
    """

    alpha: float = 1.5
    iterations: int = 5
    stage: int = 0
    mode: int = IMPORTANCE
    #: The chi-squared per degree of freedom of the iterations' weighted average.
    chisq: float = 0.0
    #: The error of the last iteration alone, before it is averaged with the others.
    sigma: float = 0.0
    _edges: list[list[float]] = field(default_factory=list, repr=False)
    _boxes: int = 1
    _calls_per_box: int = 2
    _jacobian: float = 1.0
    _sums: list[float] = field(default_factory=lambda: [0.0, 0.0], repr=False)
    _samples: int = 0

    def integrate(self, f: Integrand, low: Sequence[float], high: Sequence[float], calls: int,
                  rng: Uniforms) -> Estimate:  # fmt: skip
        """The weighted average of the iterations' integrals over the box, and its error."""
        volume = _volume(low, high)
        if self.stage == 0:
            self._edges = [[0.0, 1.0] for _ in low]
        if self.stage <= 1:
            self._sums, self._samples, self.chisq = [0.0, 0.0], 0, 0.0
        if self.stage <= 2:
            made = self._divide(calls, len(low))
            self._jacobian = volume * math.pow(len(self._edges[0]) - 1, len(low)) / made
        ranges = [(a, b - a) for a, b in zip(low, high, strict=True)]
        sampler = _Sampler(f, ranges, rng, self._jacobian)
        answer = (0.0, 0.0)
        for iteration in range(self.iterations):
            integral, variance, spread = sampler.iteration(self)
            self.sigma = math.sqrt(variance) if variance > 0 else 0.0
            answer = self._averaged(integral, variance, answer, iteration)
            self._edges = [
                _refined(edges, weights, self.alpha)
                for edges, weights in zip(self._edges, spread, strict=True)
            ]
        self.stage = 1
        return answer

    def _divide(self, calls: int, dim: int) -> int:
        """Choose the boxes and the bins for ``calls``, and answer how many that really makes."""
        bins, boxes = BINS_MAX, 1
        if self.mode != IMPORTANCE_ONLY:
            boxes = math.floor(math.pow(calls / 2.0, 1.0 / dim))
            self.mode = IMPORTANCE
            if 2 * boxes >= BINS_MAX:
                per_bin = max(boxes // BINS_MAX, 1)
                bins = min(boxes // per_bin, BINS_MAX)
                boxes = per_bin * bins
                self.mode = STRATIFIED
        cells = boxes**dim
        self._boxes, self._calls_per_box = boxes, max(calls // cells, 2)
        if bins != len(self._edges[0]) - 1:
            self._edges = [_resized(edges, bins) for edges in self._edges]
        return self._calls_per_box * cells

    def _averaged(self, integral: float, variance: float, so_far: Estimate,
                  iteration: int) -> Estimate:  # fmt: skip
        """The average with one more iteration in it, each weighed by its inverse variance."""
        weights, weighted = self._sums
        weight = 1.0 / variance if variance > 0 else 0.0
        if variance <= 0 < weights:
            weight = weights / self._samples
        if weight <= 0.0:
            return so_far[0] + (integral - so_far[0]) / (iteration + 1.0), 0.0
        q = integral - (weighted / weights if weights > 0 else 0.0)
        self._samples += 1
        self._sums = [weights + weight, weighted + integral * weight]
        if self._samples > 1:
            moved = self.chisq * (self._samples - 2.0)
            moved += (weight / (1 + weight / weights)) * q * q
            self.chisq = moved / (self._samples - 1.0)
        return self._sums[1] / self._sums[0], math.sqrt(1 / self._sums[0])


class _Sampler:
    """One integrand over one box, sampled an iteration at a time on a VEGAS grid."""

    def __init__(self, f: Integrand, ranges: list[tuple[float, float]], rng: Uniforms,
                 jacobian: float) -> None:  # fmt: skip
        self._f, self._ranges, self._rng, self._jacobian = f, ranges, rng, jacobian

    def iteration(self, grid: Vegas) -> tuple[float, float, list[list[float]]]:
        """Every box sampled once over: the integral, its variance, and each bin's share of it."""
        edges, per_box = grid._edges, grid._calls_per_box
        spread = [[0.0] * (len(own) - 1) for own in edges]
        integral = squares = 0.0
        for box in product(range(grid._boxes), repeat=len(edges)):
            found = _Moments()
            for _ in range(per_box):
                value, bins = self._point(box, edges, grid._boxes)
                found.add(value)
                if grid.mode != STRATIFIED:
                    _share(spread, bins, value * value)
            integral += found.mean * per_box
            squares += found.squares * per_box
            if grid.mode == STRATIFIED:
                _share(spread, bins, found.squares * per_box)
        return integral, squares / (per_box - 1.0), spread

    def _point(self, box: tuple[int, ...], edges: list[list[float]],
               boxes: int) -> tuple[float, list[int]]:  # fmt: skip
        """One random point of ``box``: the integrand there, weighed, and the bins it fell in."""
        volume = 1.0
        bins, point = [], []
        for at, own, (lower, width) in zip(box, edges, self._ranges, strict=True):
            z = ((at + self._rng.uniform_pos()) / boxes) * (len(own) - 1)
            k = int(z)
            across = own[k + 1] - own[k]
            bins.append(k)
            point.append(lower + (own[k] + (z - k) * across) * width)
            volume *= across
        return self._jacobian * volume * self._f(point), bins


def _share(spread: list[list[float]], bins: list[int], amount: float) -> None:
    """``accumulate_distribution``: ``amount`` added to the bin a point fell in, on every axis."""
    for own, at in zip(spread, bins, strict=True):
        own[at] += amount


def _rebinned(edges: list[float], weights: list[float], bins: int, per_bin: float) -> list[float]:
    """The edges that share ``weights`` equally among ``bins`` bins of ``per_bin`` each."""
    made = [0.0]
    new = held = 0.0
    for k, weight in enumerate(weights):
        held += weight
        old, new = new, edges[k + 1]
        while held > per_bin:
            held -= per_bin
            made.append(new - (new - old) * held / weight)
    return [*made[:bins], 1.0]


def _resized(edges: list[float], bins: int) -> list[float]:
    """``resize_grid``: the same density of bins on ``bins`` of them."""
    old = len(edges) - 1
    return _rebinned(edges, [1.0] * old, bins, old / bins)


def _smoothed(spread: list[float]) -> list[float]:
    """Each bin's share averaged with its neighbours', the two ends with one each."""
    last = len(spread) - 1
    middle = [(spread[i - 1] + spread[i] + spread[i + 1]) / 3 for i in range(1, last)]
    return [(spread[0] + spread[1]) / 2, *middle, (spread[last] + spread[last - 1]) / 2]


def _refined(edges: list[float], spread: list[float], alpha: float) -> list[float]:
    """``refine_grid``: narrower bins where the integrand varied, the change damped by ``alpha``.

    An integrand that was zero everywhere says nothing about where to look, and GSL then finds
    no new edge to write: the grid stays as it is.
    """
    if not any(spread):
        return edges
    smooth = _smoothed(spread)
    total = 0.0
    for share in smooth:
        total += share
    weights = [_damped(total / share, alpha) if share > 0 else 0.0 for share in smooth]
    summed = 0.0
    for weight in weights:
        summed += weight
    return _rebinned(edges, weights, len(weights), summed / len(weights))


def _damped(ratio: float, alpha: float) -> float:
    """Lepage's damping of a bin whose share of the total is one part in ``ratio``."""
    return math.pow((ratio - 1) / ratio / math.log(ratio), alpha)
