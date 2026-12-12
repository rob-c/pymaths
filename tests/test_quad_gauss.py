"""Gauss quadrature, against ROOT 6.40.04's ``GaussIntegrator`` and ``GaussLegendreIntegrator``."""

from __future__ import annotations

import math

import pytest

from pymaths.quad import (
    folded_both,
    folded_down,
    folded_up,
    gauss,
    gauss_legendre,
    legendre_nodes,
)

TIGHT = (1e-9, 1e-9)


def gaussian(x: float) -> float:
    return math.exp(-x * x)


def test_the_two_rules_agree_at_once_on_a_parabola() -> None:
    value, error, met = gauss(lambda x: x * x, 0.0, 3.0, *TIGHT)
    assert value == pytest.approx(9.0000000000000018, rel=1e-15)
    assert (error < 1e-14, met) == (True, True)
    assert gauss(gaussian, 1.0, 1.0, *TIGHT) == (0.0, 0.0, True)


def test_an_interval_is_halved_until_the_rules_agree_on_it() -> None:
    """A kink at zero leaves ROOT's own error in the answer, digit for digit."""
    value, _error, met = gauss(lambda x: math.sqrt(abs(x)), -1.0, 1.0, *TIGHT)
    assert (value, met) == (pytest.approx(1.3333333334747286, rel=1e-14), True)


def test_a_rule_that_never_agrees_gives_up_where_the_interval_vanishes() -> None:
    """What is left is the 8-point sum, not scaled to the interval, as CERNLIB leaves it."""
    value, error, met = gauss(lambda x: 1 / x, 0.0, 1.0, *TIGHT)
    assert (value, error, met) == (
        pytest.approx(382504387994301.88, rel=1e-14),
        pytest.approx(1.3257437007437058, rel=1e-14),
        False,
    )


def test_an_infinite_range_is_folded_before_it_is_integrated() -> None:
    assert gauss(folded_both(gaussian), 0.0, 1.0, *TIGHT)[0] == pytest.approx(
        1.7724538509055159, rel=1e-13
    )
    assert gauss(folded_up(gaussian, 0.5), 0.0, 1.0, *TIGHT)[0] == pytest.approx(
        0.4249459190399677, rel=1e-13
    )
    assert gauss(folded_down(gaussian, 0.5), 0.0, 1.0, *TIGHT)[0] == pytest.approx(
        1.3475079318655505, rel=1e-13
    )


def test_gauss_legendre_is_one_rule_over_the_range() -> None:
    three = legendre_nodes(3, 1e-9)
    assert gauss_legendre(lambda x: math.sqrt(abs(x)), -1.0, 1.0, three) == pytest.approx(
        0.97790192977043211, rel=1e-7
    )
    assert gauss_legendre(lambda x: x * x, 0.0, 3.0, three) == pytest.approx(9.0, rel=1e-13)
