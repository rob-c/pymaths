"""Feldman and Cousins' intervals, against those ROOT 6.40's ``TFeldmanCousins`` prints."""

from __future__ import annotations

import pytest

from pymaths.limits import FeldmanCousins
from pymaths.limits.feldman import NOT_FOUND

#: ``(level, observed, background)`` and ROOT's lower and upper limits, on the PRD's scan.
ROOTS_INTERVALS = [
    ((0.9, 0.0, 0.0), (0.0, 2.44)),
    ((0.9, 0.0, 12.0), (0.0, 0.67)),
    ((0.9, 1.0, 0.0), (0.11, 4.36)),
    ((0.9, 4.0, 0.5), (1.17, 8.1)),
    ((0.9, 10.0, 3.0), (2.635, 13.505)),
    ((0.95, 17.0, 3.0), (6.765, 23.81)),
]


@pytest.mark.parametrize(("asked", "expected"), ROOTS_INTERVALS)
def test_an_interval_is_roots(asked, expected):
    level, observed, background = asked
    found = FeldmanCousins(level).interval(observed, background)
    assert found == pytest.approx(expected, rel=1e-12)


def test_a_search_may_start_where_the_count_says_the_upper_limit_is_past():
    """Seventeen over nothing has an upper limit past the outcomes ranked by the slow search,
    so ROOT's quick one gives another answer there; both are ROOT's."""
    scan = FeldmanCousins(0.9)
    assert scan.interval(17.0, 0.0) == pytest.approx((11.04, 25.02), rel=1e-12)
    assert scan.interval(17.0, 0.0, 17.0) == pytest.approx((11.04, 28.045), rel=1e-12)


def test_a_count_outside_every_interval_of_the_scan_has_no_lower_limit():
    """The upper one is then the second signal tried, which is where ROOT's search stops."""
    scan = FeldmanCousins(0.9, least=1.0, step=0.02, steps=950, outcomes=20)
    assert scan.interval(30.0, 2.5) == (NOT_FOUND, 1.02)


def test_a_scan_that_stops_inside_the_interval_finds_no_upper_limit():
    assert FeldmanCousins(0.9, steps=10).interval(0.0, 0.0) == (0.0, 0.0)


def test_a_table_of_no_outcomes_is_refused():
    with pytest.raises(ValueError, match="at least one outcome"):
        FeldmanCousins(outcomes=0).interval(1.0, 0.0)


def test_a_level_the_outcomes_never_reach_takes_them_all():
    """Two outcomes of a mean of nine hold next to nothing, so both are in the interval."""
    scan = FeldmanCousins(0.9, least=9.0, step=0.5, steps=2, outcomes=2)
    assert scan.interval(1.0, 0.0) == (9.0, 0.0)
