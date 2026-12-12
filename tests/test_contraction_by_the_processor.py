"""Whole arrays fused by the processor, through NumPy's complex multiply, and worked out."""

from __future__ import annotations

import numpy as np
import pytest

from pymaths import contraction
from pymaths.contraction import fma

SPECIAL = (0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 5e-324, 1e308, 1.7e308, 1e-200, 3e-162)


@pytest.fixture(params=["by the processor", "worked out"])
def way(request, monkeypatch):
    """Each way an array is fused, the first only where NumPy's loop does fuse."""
    fused = request.param == "by the processor"
    if fused and not contraction._complex_fuses():
        pytest.skip("NumPy's complex multiply does not fuse on this machine")
    monkeypatch.setattr(contraction, "_complex_fuses", lambda: fused)


def test_every_length_of_array_is_rounded_once(way) -> None:
    rng = np.random.default_rng(5)
    for count in (*range(34), contraction._AT_ONCE + 1):
        a, b = rng.normal(size=(2, count)) * 10.0 ** rng.integers(-30, 30, (2, count))
        c = -a * b * (1.0 + 1e-16 * rng.normal(size=count))
        exact = [fma(*map(float, one)) for one in zip(a, b, c, strict=True)]
        assert fma(a, b, c).tolist() == exact


def test_infinities_signed_zeros_and_the_ends_of_the_range_are_as_one_number_s(way) -> None:
    a, b, c = (x.ravel() for x in np.meshgrid(SPECIAL, SPECIAL, SPECIAL))
    exact = np.array([fma(*map(float, one)) for one in zip(a, b, c, strict=True)])
    found = fma(a, b, c)
    assert np.array_equal(found, exact, equal_nan=True)
    numbers = ~np.isnan(exact)
    assert np.array_equal(np.signbit(found[numbers]), np.signbit(exact[numbers]))


def test_an_array_keeps_its_shape_and_its_operands(way) -> None:
    a = np.arange(6.0).reshape(2, 3)
    assert fma(a, 2.0, np.ones(3)).tolist() == [[1.0, 3.0, 5.0], [7.0, 9.0, 11.0]]
    assert a.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]


def test_numpy_s_multiply_is_not_believed_where_it_rounds_twice(monkeypatch) -> None:
    contraction._complex_fuses.cache_clear()
    monkeypatch.setattr(contraction, "_complex_fma", lambda a, b, c: a * b + c)
    assert not contraction._complex_fuses()
    contraction._complex_fuses.cache_clear()
