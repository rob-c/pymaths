"""Pseudo-experiments for CLs, drawn in ROOT's order from ROOT's stream.

An experiment draws, for every bin with a signal, a count of signal and background together
and then a count of the background alone. Before that it may move the expected contents: each
bin by a Gaussian of its own error, and each channel by its systematics, whose sources are
shared between channels of the same source's name. It moves them twice over, because a weight
is a ratio of likelihoods and one set of moved contents on both sides of it would be biased.

Every draw depends on how many the ones before it took, so the experiments are walked one
number at a time. What each number costs is a look-up, though: a block of the generator's
draws is taken at once, with what a Gaussian started at each of them would come to and the
running logarithm a Poisson count of few is a search of (see :mod:`pyrandom.poisson`). The
statistics and weights are then worked out for all the experiments together.
"""

from __future__ import annotations

import itertools
import math
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol, TypeVar

import numpy as np
from pyrandom import gauss, libm, poisson

from ..contraction import fmuladd

__all__ = ["Channel", "Generator", "observed_statistic", "pseudo_experiments"]

#: How many draws are taken from the generator at a time, at least.
BLOCK = 1 << 19

#: The mean from which a count is drawn by rejection, and from which it is a Gaussian.
REJECTION = 25.0
GAUSSIAN = 1e9

#: How near a running logarithm may come to a count's threshold before the product itself is
#: formed to say which side it falls: far more than a block's sum can be out by.
DOUBTFUL = 1e-6

#: The weight's logarithm is held under this, where an exponential would overflow, and the
#: statistic a background-free bin's event counts for.
GREATEST = 710.0
BACKGROUND_FREE = 20.0


Made = TypeVar("Made")


class Generator(Protocol):
    """What is asked of a generator: draws, and to be put back where the last one used is."""

    @property
    def state(self) -> dict[str, Any]: ...

    def set_state(self, state: dict[str, Any]) -> None: ...

    def rndm(self, n: int) -> Any: ...


@dataclass
class Channel:
    """One histogram's worth of expectation, its under- and overflow the first and last bins.

    ``precision`` is the type the histograms keep their contents in, which moved contents are
    rounded to when they are stored.
    """

    signal: Any
    background: Any
    data: Any
    signal_errors: Any
    background_errors: Any
    #: The relative errors of the systematics' sources on each, and the sources' names.
    signal_systematics: Sequence[float] = ()
    background_systematics: Sequence[float] = ()
    sources: Sequence[str] = ()
    signal_precision: Any = np.float64
    background_precision: Any = np.float64


class _Exhausted(Exception):
    """An experiment ran past the draws taken so far, and is to be made again with more."""


class _Draws:
    """The generator's draws a block at a time, and the numbers ROOT would make of them."""

    def __init__(self, generator: Generator) -> None:
        self.generator = generator
        self._draws = np.empty(0)
        self._values: list[float] = []
        self._links: list[int] = []
        self._logs = [0.0]
        #: The next draw's place in the block, and the block's draws of the earlier one.
        self.at = 0
        self._kept = 0
        self._state = generator.state

    def more(self) -> None:
        """Forget the draws used, and take at least as many again as are left."""
        left = self._draws[self.at :]
        self._state, self._kept, self.at = self.generator.state, len(left), 0
        fresh = np.asarray(self.generator.rndm(max(BLOCK, 2 * len(left))), dtype=np.float64)
        self._draws = np.concatenate([left, fresh])
        values, links = gauss.every_start(self._draws)
        self._values, self._links = values.tolist(), links.tolist()
        self._logs = np.concatenate([[0.0], np.cumsum(-np.log(self._draws))]).tolist()

    def complete(self, make: Callable[[], Made]) -> Made:
        """What ``make`` makes, made again from its first draw with more at hand if it runs out."""
        while True:
            start = self.at
            try:
                return make()
            except _Exhausted:
                self.at = start
                self.more()

    def settle(self) -> None:
        """Put the generator back to just after the last draw used."""
        self.generator.set_state(self._state)
        if self.at > self._kept:
            self.generator.rndm(self.at - self._kept)

    def normals(self, count: int) -> Any:
        """``count`` numbers of ``Gaus(0, 1)``."""
        at, size, values, links = self.at, len(self._draws), self._values, self._links
        made = []
        for _ in range(count):
            if at >= size or links[at] > size:
                raise _Exhausted
            made.append(values[at])
            at = links[at]
        self.at = at
        return np.array(made)

    def count(self, mean: float) -> int:
        """``Poisson(mean)``."""
        if not mean > 0:
            return 0
        if mean >= REJECTION:
            return self._many(mean)
        at, logs = self.at, self._logs
        crossing = logs[at] + mean
        end = bisect_left(logs, crossing, at + 1)
        if end >= len(logs):
            raise _Exhausted
        if logs[end] - crossing < DOUBTFUL or crossing - logs[end - 1] < DOUBTFUL:
            return int(poisson.product_one(self._one, mean))
        self.at = end
        return end - at - 1

    def _many(self, mean: float) -> int:
        if mean < GAUSSIAN:
            return int(poisson.rejection_one(self._one, mean))
        return int(fmuladd(gauss.one(self._one), math.sqrt(mean), mean) + 0.5)

    def _one(self) -> float:
        if self.at >= len(self._draws):
            raise _Exhausted
        self.at += 1
        return float(self._draws[self.at - 1])


@dataclass
class _Contents:
    """The channels' expected contents side by side, and where each channel's bins are."""

    signal: Any
    background: Any
    spans: list[slice] = field(default_factory=list)

    @classmethod
    def of(cls, channels: Sequence[Channel]) -> _Contents:
        sizes = np.cumsum([0, *(len(channel.signal) for channel in channels)]).tolist()
        spans = [slice(low, high) for low, high in itertools.pairwise(sizes)]
        signal = np.concatenate([_floats(channel.signal) for channel in channels])
        background = np.concatenate([_floats(channel.background) for channel in channels])
        return cls(signal, background, spans)

    def copy(self) -> _Contents:
        return _Contents(self.signal.copy(), self.background.copy(), self.spans)


def _floats(values: Any) -> Any:
    return np.asarray(values, dtype=np.float64)


def observed_statistic(channels: Sequence[Channel]) -> float:
    """The test statistic of the data: ``d * log((s + b) / b)`` over bins with both."""
    total = 0.0
    for channel in channels:
        s, b, d = (_floats(one) for one in (channel.signal, channel.background, channel.data))
        use = (s > 0) & (b > 0)
        for part in (d[use] * libm.log((s[use] + b[use]) / b[use])).tolist():
            total += part
    return total


def _table(contents: _Contents) -> Any:
    """What an event in each bin adds to the statistic: ``log(1 + s/b)``, for the contents
    as they were before any were moved."""
    s, b = contents.signal, contents.background
    table = np.zeros(len(s))
    use = (s > 0) & (b > 0)
    table[use] = libm.log((s[use] + b[use]) / b[use])
    table[(s > 0) & (b == 0)] = BACKGROUND_FREE
    return table


class _Mover:
    """Moves the contents by their errors, for one experiment at a time."""

    def __init__(self, channels: Sequence[Channel], contents: _Contents, stat: bool) -> None:
        self.channels, self.contents, self.stat = channels, contents, stat
        #: Every source's name once, sorted: ROOT tosses for them in that order.
        self.sources = sorted({name for channel in channels for name in channel.sources})

    @property
    def moves(self) -> bool:
        return self.stat or bool(self.sources)

    def move(self, draws: _Draws, into: _Contents) -> None:
        """Draw one set of contents. The flow bins are never drawn again, only scaled, and so
        carry every experiment's scale so far - which is what ROOT's do."""
        scales = self._scales(draws) if self.sources else [None] * len(self.channels)
        for channel, span, scale in zip(self.channels, self.contents.spans, scales, strict=True):
            self._move(
                draws, self.contents.signal[span], into.signal[span],
                (channel.signal_errors, channel.signal_precision, scale and scale[0]),
            )  # fmt: skip
            self._move(
                draws, self.contents.background[span], into.background[span],
                (channel.background_errors, channel.background_precision, scale and scale[1]),
            )  # fmt: skip

    def _scales(self, draws: _Draws) -> list[tuple[float, float]]:
        """Each channel's relative move, tossed again until none is left with nothing."""
        while True:
            tossed = dict(zip(self.sources, draws.normals(len(self.sources)).tolist(), strict=True))
            found = [_scale(channel, tossed) for channel in self.channels]
            if not any(signal < -1.0 or background < -0.9 for signal, background in found):
                return found

    def _move(self, draws: _Draws, old: Any, new: Any, how: tuple[Any, Any, Any]) -> None:
        errors, precision, scale = how
        moved = old[1:-1]
        if self.stat:
            moved = moved + _floats(errors)[1:-1] * draws.normals(len(moved))
        new[1:-1] = moved.astype(precision)
        if scale is not None:
            new[:] = ((1 + scale) * new).astype(precision)


def _scale(channel: Channel, tossed: dict[str, float]) -> tuple[float, float]:
    """The sum over a channel's sources of each one's toss times its error."""
    signal = background = 0.0
    for name, on_signal, on_background in zip(
        channel.sources, channel.signal_systematics, channel.background_systematics, strict=True
    ):
        signal = float(fmuladd(float(on_signal), tossed[name], signal))
        background = float(fmuladd(float(on_background), tossed[name], background))
    return signal, background


@dataclass
class _Drawn:
    """Every experiment's counts, and the contents they were drawn from."""

    #: The counts drawn with the signal and without it, by experiment and bin, at zero in a
    #: bin with no signal, where nothing is drawn.
    with_signal: Any
    without: Any
    #: The first and second set of contents, by experiment too where they were moved.
    first: _Contents
    second: _Contents


def pseudo_experiments(
    channels: Sequence[Channel], count: int, generator: Generator, stat: bool = False
) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
    """Run ``count`` experiments: the background's statistics and weights, then the signal's.

    ``stat`` moves each bin by its own error as well as by the systematics. The generator is
    left after the last draw ROOT would have used.
    """
    contents = _Contents.of(channels)
    mover = _Mover(channels, contents, stat)
    draws = _Draws(generator)
    drawn = _moved(mover, count, draws) if mover.moves else _still(contents, count, draws)
    draws.settle()
    return _read(drawn, _table(contents))


def _still(contents: _Contents, count: int, draws: _Draws) -> _Drawn:
    """Experiments whose contents are the ones given."""
    bins = np.flatnonzero(contents.signal != 0)
    rates = _rates(contents, bins)
    made = np.zeros((2, count, len(contents.signal)))
    for at in range(count):
        made[:, at, bins] = draws.complete(partial(_counts, draws, rates))
    return _Drawn(made[0], made[1], contents, contents)


def _moved(mover: _Mover, count: int, draws: _Draws) -> _Drawn:
    """Experiments that each move the contents, twice, before they draw."""
    size = len(mover.contents.signal)
    made = np.zeros((2, count, size))
    kept = [_Contents(np.empty((count, size)), np.empty((count, size))) for _ in range(2)]
    moved = [mover.contents, mover.contents]
    for at in range(count):
        moved, bins, counts = draws.complete(partial(_experiment, mover, moved, draws))
        made[:, at, bins] = counts
        for all_of, one in zip(kept, moved, strict=True):
            all_of.signal[at], all_of.background[at] = one.signal, one.background
    return _Drawn(made[0], made[1], *kept)


def _experiment(
    mover: _Mover, last: list[_Contents], draws: _Draws
) -> tuple[list[_Contents], Any, Any]:
    """Two sets of contents moved on from the ``last`` ones, the bins of the first that have a
    signal, and the counts drawn in them."""
    moved = [one.copy() for one in last]
    for one in moved:
        mover.move(draws, one)
    bins = np.flatnonzero(moved[0].signal != 0)
    return moved, bins, _counts(draws, _rates(moved[0], bins))


def _rates(contents: _Contents, bins: Any) -> list[tuple[float, float]]:
    """The expectation in each of ``bins``, with the signal and without."""
    s, b = contents.signal[bins], contents.background[bins]
    return list(zip((s + b).tolist(), b.tolist(), strict=True))


def _counts(draws: _Draws, rates: list[tuple[float, float]]) -> Any:
    """One experiment's counts, with the signal and without."""
    pairs = [(draws.count(both), draws.count(alone)) for both, alone in rates]
    return np.array(pairs, dtype=np.float64).reshape(-1, 2).T


def _read(drawn: _Drawn, table: Any) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
    """The statistics and the weights, summed bin by bin as ROOT sums them."""
    count, size = drawn.with_signal.shape
    sums = np.zeros((4, count))
    for at in range(size):
        s, s2 = drawn.first.signal[..., at], drawn.second.signal[..., at]
        b, b2 = drawn.first.background[..., at], drawn.second.background[..., at]
        seen, alone = drawn.with_signal[:, at], drawn.without[:, at]
        value = np.full(count, table[at])
        sums[0] = fmuladd(alone, value, sums[0])
        sums[1] = fmuladd(seen, value, sums[1])
        drawn_in = s != 0
        sums[2] += np.where(drawn_in, _logarithm(alone, (s2, b2, b), (s, b)), 0.0)
        sums[3] += np.where(drawn_in, _logarithm(seen, (s, b, b2), (s, b2)), 0.0)
    weights = libm.exp(np.where(sums[2:] < GREATEST, sums[2:], GREATEST))
    return (sums[0], weights[0]), (sums[1], weights[1])


def _logarithm(counts: Any, ratio: tuple[Any, Any, Any], bare: tuple[Any, Any]) -> Any:
    """One bin's part of a weight's logarithm: the likelihood of ``counts`` of signal and
    background over that of another background, by ``ratio``'s three expectations.

    Where that other background is zero an event is worth a fixed amount, and where the
    signal is not positive there is nothing to add; ``bare`` holds the two that decide it.
    """
    s, b, other = (np.broadcast_to(one, counts.shape) for one in ratio)
    signal, against = (np.broadcast_to(one, counts.shape) for one in bare)
    parts = np.zeros(len(counts))
    full = (s > 0) & (other > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = libm.log((s[full] + b[full]) / other[full])
        parts[full] = counts[full] * logs - s[full] - b[full] + other[full]
    empty = ~full & (signal > 0) & (against == 0)
    parts[empty] = BACKGROUND_FREE * counts[empty] - signal[empty]
    return parts
