"""The confidence levels of a search, read from its pseudo-experiments.

Each pseudo-experiment has a test statistic - the sum over its bins of the count times
``log(1 + s/b)`` - and a weight, the likelihood ratio that turns an experiment drawn under one
hypothesis into one of the other. CLb is how often the background alone gives a statistic
under the one observed, CLsb how often the signal with it does, and CLs their ratio (Junk,
hep-ex/9902006). The expected levels are the same read at a quantile of the background's
statistics instead of at the data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["DISCOVERY_ONE_SIDED", "DISCOVERY_TWO_SIDED", "ConfidenceLevel"]

#: The parts of a sorted sample below two and one deviations under its median, the median, and
#: one and two deviations above it.
QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)

#: The chances of three and of five deviations, by the LEP Higgs working group's definition
#: and by the other.
DISCOVERY_ONE_SIDED = (2.6998e-3, 5.7330e-7)
DISCOVERY_TWO_SIDED = (1.349898e-3, 2.866516e-7)


class _Sample:
    """One hypothesis's statistics in order, each with its weight."""

    def __init__(self, statistics: Any, weights: Any) -> None:
        statistics = np.asarray(statistics, dtype=np.float64)
        order = np.argsort(statistics, kind="stable")
        self.statistics = statistics[order]
        self.weights = np.asarray(weights, dtype=np.float64)[order]

    def at(self, deviations: int) -> float:
        """The statistic ``deviations`` above the median, as a place in the sorted sample."""
        count = len(self.statistics)
        place = min(count, max(1, int(count * QUANTILES[deviations + 2])))
        return float(self.statistics[place])

    def up_to(self, statistic: float) -> int:
        """How many are not above ``statistic``."""
        return int(np.searchsorted(self.statistics, statistic, side="right"))

    def below(self, statistic: float) -> int:
        return int(np.searchsorted(self.statistics, statistic, side="left"))

    def weighed(self, count: int) -> float:
        """The chance of the first ``count`` under the other hypothesis."""
        return _total(self.weights[:count] / len(self.weights))


def _total(values: Any) -> float:
    """A sum from left to right, which is how a loop adds and NumPy's ``sum`` does not."""
    return float(np.cumsum(values)[-1]) if len(values) else 0.0


class ConfidenceLevel:
    """What the pseudo-experiments say of one observed statistic."""

    def __init__(
        self, observed: float, background: tuple[Any, Any], signal: tuple[Any, Any],
        discovery: tuple[float, float] = DISCOVERY_ONE_SIDED,
    ) -> None:  # fmt: skip
        """``background`` and ``signal`` are each the statistics and the weights of the
        experiments made without the signal and with it."""
        self.observed = observed
        self.background = _Sample(*background)
        self.signal = _Sample(*signal)
        self.discovery = discovery

    def clb(self, from_signal: bool = False) -> float:
        """How often the background gives less than was observed: counted among its own
        experiments, or weighed ``from_signal``'s."""
        if from_signal:
            under = self.signal.weights[: self.signal.below(self.observed)]
            return _total(1 / (under * len(self.signal.weights)))
        return self.background.below(self.observed) / len(self.background.weights)

    def clsb(self, from_signal: bool = False) -> float:
        """How often signal and background give no more than was observed. Counted among the
        signal's own experiments it is the last one's place from zero, as ROOT has it."""
        if from_signal:
            return max(self.signal.up_to(self.observed) - 1, 0) / len(self.signal.weights)
        return self.background.weighed(self.background.up_to(self.observed))

    def expected_clsb(self, deviations: int = 0) -> float:
        """CLsb at the background's median, or ``deviations`` towards fewer events."""
        return self.background.weighed(self._background_up_to(-deviations))

    def expected_clb(self, deviations: int = 0) -> float:
        """CLb at the background's median, or ``deviations`` towards fewer events."""
        return self._background_up_to(-deviations) / len(self.background.weights)

    def expected_clb_of_signal(self, deviations: int = 0) -> float:
        """CLb at the median of signal and background, or ``deviations`` towards more events."""
        return self.signal.weighed(self.signal.up_to(self.signal.at(deviations)))

    def _background_up_to(self, deviations: int) -> int:
        return self.background.up_to(self.background.at(deviations))

    def average_clsb(self) -> float:
        """CLsb averaged over the background's experiments."""
        count = len(self.background.weights)
        return _total(np.cumsum(self.background.weights / count) / count)

    def average_cls(self) -> float:
        """CLs averaged over the background's experiments."""
        count = len(self.background.weights)
        places = np.arange(1, count + 1) / count
        return _total(np.cumsum(self.background.weights / count) / count / places)

    def discovery_probability(self, chance: float) -> float:
        """How often the signal is seen at a background chance of no more than ``chance``."""
        count = len(self.signal.weights)
        # ROOT's loop reads one place past the sample first, which holds nothing it filled;
        # the sum here is of the sample alone, from its greatest statistic down.
        summed = np.cumsum(1 / (self.signal.weights[::-1] * count))
        return min(int(np.count_nonzero(summed <= chance)), count - 1) / count
