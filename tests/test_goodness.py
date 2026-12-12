"""Goodness of fit, against ROOT 6.40.04's ``GoFTest`` and ``TH1::AndersonDarlingTest``."""

from __future__ import annotations

import math

import pytest

from pymaths.goodness import (
    anderson_darling,
    anderson_darling_binned,
    anderson_darling_p,
    anderson_darling_two,
    anderson_darling_two_p,
    kolmogorov_distance,
)

#: Two small samples in increasing order, two observations in the first the same.
ONE, OTHER = [0.1, 0.5, 0.7, 0.7, 0.9, 1.3, 2.2], [0.3, 0.4, 0.7, 1.9, 2.5]


def normal(x: float, mean: float = 0.0, sigma: float = 1.0) -> float:
    return 0.5 * math.erfc(-(x - mean) / (sigma * math.sqrt(2)))


@pytest.mark.parametrize(
    ("cumulative", "statistic", "chance", "distance"),
    [
        ([normal(x) for x in ONE], 3.521745934098645, 0.014988205598312598, 0.5486053184168702),
        ([1 - math.exp(-x) for x in ONE], 0.38710673048748667, 0.8614286604015119,
         0.2506121974302237),
        ([normal(math.log(x), 0.8, 0.9) for x in ONE], 5.810472635948718, 0.0011840762242477654,
         0.5820136822952313),
    ],
)  # fmt: skip
def test_one_sample_is_tested_against_its_cumulative_probabilities(
    cumulative: list[float], statistic: float, chance: float, distance: float
) -> None:
    assert anderson_darling(cumulative) == pytest.approx(statistic, rel=1e-12)
    assert anderson_darling_p(anderson_darling(cumulative)) == pytest.approx(chance, rel=1e-10)
    assert kolmogorov_distance(cumulative) == pytest.approx(distance, rel=1e-12)


def test_an_observation_the_distribution_does_not_allow_leaves_no_finite_statistic() -> None:
    assert anderson_darling([0.2, 1.0]) == math.inf
    assert math.isnan(anderson_darling([0.2, 1.5]))
    assert anderson_darling_p(-1.0) == 0.0


def test_two_samples_are_tested_against_each_other() -> None:
    found = anderson_darling_two(ONE, OTHER)
    assert found == pytest.approx(-0.9042673876112604, rel=1e-12)
    assert anderson_darling_two_p(found) == pytest.approx(0.9291320476108471, rel=1e-12)


def test_two_binned_counts_are_observations_at_the_centres_of_their_bins() -> None:
    centres = [i + 0.5 for i in range(10)]
    full = (centres, [(i * 7) % 5 + 1 for i in range(10)])
    other = [(x, (i * 3) % 4) for i, x in enumerate(centres) if (i * 3) % 4]
    found = anderson_darling_binned(full, ([x for x, _ in other], [n for _, n in other]))
    assert found == pytest.approx(-1.1151060288547723, rel=1e-12)
    assert anderson_darling_two_p(found) == pytest.approx(0.9985878374378229, rel=1e-12)


def test_a_statistic_beyond_the_quantiles_is_extrapolated() -> None:
    assert anderson_darling_two_p(50.0) == pytest.approx(0.0, abs=1e-12)
    assert 0.99999 < anderson_darling_two_p(-5.0) <= 1.0


@pytest.mark.parametrize(
    ("size", "statistic"), [(999, 0.91350152324095124), (1000, 0.76504204636443185)]
)
def test_from_2000_observations_on_the_variance_takes_its_limiting_sums(
    size: int, statistic: float
) -> None:
    """The two sizes are either side of the switch: 1999 observations together, and 2000."""
    one, other = [i + 0.5 for i in range(size)], [1.03 * i + 0.25 for i in range(1000)]
    assert anderson_darling_two(one, other) == pytest.approx(statistic, rel=1e-11)
