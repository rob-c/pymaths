"""The tails' last digits: ROOT 6.40.04's on macOS arm64, whose compiler fuses multiply-adds."""

from __future__ import annotations

import platform
import sys
from typing import Any

import pytest

from pymaths import tails
from pymaths.contraction import contracts

ROOTS_MACHINE = sys.platform == "darwin" and contracts(platform.machine())


def roots(expected: float) -> Any:
    """The number itself on the machine it was printed on, and all but its last digits elsewhere."""
    return expected if ROOTS_MACHINE else pytest.approx(expected, rel=1e-13)


@pytest.mark.parametrize(
    ("p", "ndf", "expected"),
    [
        (0.94999999999999996, 1, 3.8414588206759888),
        (0.90000000000000002, 3, 6.2513886311725919),
        (0.68000000000000005, 5, 5.860802259697782),
        (0.98999999999999999, 5, 15.086272469385916),
        (0.5, 0.20000000000000001, 0.0011867822089204573),
        (0.999, 0.20000000000000001, 6.7273536299215015),
        (0.99999990000000005, 30, 88.791994087031995),
        (0.01, 20, 8.2603983325601931),
    ],
)
def test_a_chi_square_quantile_is_roots_to_the_last_digit(
    p: float, ndf: float, expected: float
) -> None:
    """Few degrees of freedom, many, and the fractional ones that take AS 91's other starts."""
    assert tails.chisquare_quantile(p, ndf) == roots(expected)


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0.29999999999999999, 1.0957979948180756),
        (2.7000000000000002, 0.43482055365510464),
        (7.0999999999999996, 6.7672934793847697),
        (55.5, 166.32150615984037),
        (2345.5999999999999, 15853.990323630404),
        (300000000, 5555787900.9454346),
    ],
)
def test_the_logarithm_of_the_gamma_function_is_roots(x: float, expected: float) -> None:
    assert tails.log_gamma(x) == roots(expected)


@pytest.mark.parametrize(
    ("a", "x", "expected"),
    [
        (2.5, 1.3, 0.23863473215498604),
        (0.5, 1.9199999999999999, 0.94995647875129496),
        (11.300000000000001, 14.199999999999999, 0.81479510171693659),
        (30.100000000000001, 12.699999999999999, 2.2852344464981777e-05),
    ],
)
def test_the_incomplete_gamma_function_is_roots(a: float, x: float, expected: float) -> None:
    assert tails.incomplete_gamma(a, x) == roots(expected)
