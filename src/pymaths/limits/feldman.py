"""Feldman and Cousins' unified interval for a Poisson count over a known background.

For each signal ``mu`` in a scan, the outcomes are taken in order of how much likelier ``mu``
makes them than the best signal that is not negative would, until they hold the confidence
level; ``mu`` is in the interval if the count observed is between the least and greatest of
them (Phys. Rev. D57, 3873). The scan's range and step are the precision of the answer, so
they are the caller's to choose. The signals are tried a block at a time: each needs a table
of every outcome, and a table per signal one by one is where the time would go.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from pyrandom import libm

from ..contraction import fmuladd
from ..tails import log_gamma

__all__ = ["NOT_FOUND", "FeldmanCousins"]

#: The lower limit where no signal of the scan has the observed count in its interval.
NOT_FOUND = -999.0

#: How many signals have their tables made together.
BLOCK = 256


@dataclass(frozen=True)
class FeldmanCousins:
    """A scan for the interval: its confidence level, the signals tried, and the outcomes."""

    #: The confidence level, as a fraction.
    level: float = 0.9
    #: The least signal tried, the step between signals, and how many steps are taken.
    least: float = 0.0
    step: float = 0.005
    steps: int = 10000
    #: How many outcomes a table holds: the counts from zero to one less than this.
    outcomes: int = 50

    def interval(
        self, observed: float, background: float, jump: float = 0.0
    ) -> tuple[float, float]:
        """The lower and upper limits: the first signal whose interval has ``observed`` in it,
        and the first after it whose interval has not.

        The second search starts ``jump`` further on, for a caller who knows the upper limit
        is past there. A lower limit not found is :data:`NOT_FOUND`, and an upper one zero.
        """
        if self.outcomes < 1:
            raise ValueError("A Feldman-Cousins table needs at least one outcome to rank.")
        lower, at = NOT_FOUND, 0
        for index, mu, inside in self._scan(0, 0.0, observed, background):
            if inside:
                lower, at = mu, index
                break
        for _, mu, inside in self._scan(at + 1, jump, observed, background):
            if not inside:
                return lower, mu
        return lower, 0.0

    def _scan(
        self, first: int, jump: float, observed: float, background: float
    ) -> Iterator[tuple[int, float, bool]]:
        """Each signal from step ``first`` on, and whether its interval has ``observed``."""
        for start in range(first, self.steps + 1, BLOCK):
            at = np.arange(start, min(start + BLOCK, self.steps + 1))
            signals = fmuladd(at.astype(np.float64), self.step, self.least) + jump
            inside = self._holds(signals, observed, background)
            yield from zip(at.tolist(), signals.tolist(), inside.tolist(), strict=True)

    def _holds(self, signals: Any, observed: float, background: float) -> Any:
        """Whether each signal's interval of outcomes has ``observed`` in it."""
        counts = np.arange(self.outcomes, dtype=np.float64)
        best = _poisson(counts, np.maximum(counts - background, 0.0) + background)
        table = _poisson(counts, signals[:, None] + background)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(best == 0.0, 0.0, table / best)
        ranked = np.argsort(-ratios, axis=1, kind="stable")
        held = np.cumsum(np.take_along_axis(table, ranked, axis=1), axis=1) >= self.level
        last = np.where(held.any(axis=1), held.argmax(axis=1), self.outcomes - 1)[:, None]
        highest = np.take_along_axis(np.maximum.accumulate(ranked, axis=1), last, axis=1)[:, 0]
        lowest = np.take_along_axis(np.minimum.accumulate(ranked, axis=1), last, axis=1)[:, 0]
        return (observed <= highest) & (observed >= lowest)


def _poisson(counts: Any, means: Any) -> Any:
    """``TMath::Poisson``: the chance of each count, of a mean that is not negative."""
    shape = np.broadcast_shapes(counts.shape, means.shape)
    means = np.broadcast_to(means, shape)
    factorials = np.array([log_gamma(count + 1.0) for count in counts.tolist()])
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = fmuladd(np.broadcast_to(counts, shape), libm.log(means), -factorials) - means
    return libm.exp(np.where(counts == 0.0, -means, logs))
