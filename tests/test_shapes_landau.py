"""The Landau density against ROOT 6.40.04's own, which ``tests/data/landau.C`` printed."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pymaths.contraction import CONTRACTS
from pymaths.shapes import landau_pdf

ROOTS = np.loadtxt(Path(__file__).parent / "data" / "landau-arm64-6.40.txt")
#: ROOT's numbers were printed where a multiply-add is fused. Elsewhere each of the ten or so
#: rounds twice, and so does a ratio of them.
REL = 0.0 if CONTRACTS else 1e-13


def test_the_density_is_roots_in_every_region_for_an_array_and_for_a_number() -> None:
    x, density = ROOTS.T
    np.testing.assert_allclose(landau_pdf(x), density, rtol=REL, atol=0.0)
    np.testing.assert_allclose([landau_pdf(float(at)) for at in x], density, rtol=REL, atol=0.0)


def test_an_array_keeps_its_shape_and_each_point_its_own_scale() -> None:
    x = np.array([[-6.0, 0.0], [7.0, 400.0]])
    xi = np.array([1.0, 2.0])
    expected = [[float(landau_pdf(v, w)) for v, w in zip(row, xi, strict=True)] for row in x]
    assert landau_pdf(x, xi).tolist() == expected
    assert landau_pdf(2.0, np.array([1.0, -1.0, 0.0])).tolist() == [float(landau_pdf(2.0)), 0, 0]
    assert landau_pdf(np.array([])).shape == (0,)


@pytest.mark.filterwarnings("error")
def test_the_far_ends_of_the_line_are_nought_and_what_is_past_them_is_not_a_number() -> None:
    for at in (-1e300, -math.inf, -24.0, 1e300):
        assert float(landau_pdf(at)) == 0.0
        assert landau_pdf(np.array([at, at])).tolist() == [0.0, 0.0]
    for at in (math.inf, math.nan):
        assert math.isnan(float(landau_pdf(at)))
        assert np.isnan(landau_pdf(np.array([at]))).all()
