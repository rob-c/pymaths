"""Unit tests for pymaths.interp splines, smoothers, and SuperSmoother."""

from __future__ import annotations

import numpy as np
import pytest

from pymaths.interp import (
    CUBIC,
    QUINTIC,
    Delaunay,
    Spline,
    TriangulationError,
    approx1,
    collapse_ties,
    design_matrix,
    evenly_spread,
    fit_spline,
    knot_positions,
    ksmooth,
    lowess,
    save_text,
    smooth,
    spread,
    supsmu,
    use_error_type,
)


def test_cubic_and_quintic_splines_reproduce_polynomials() -> None:
    xs, _step = evenly_spread(0.0, 4.0, 9)
    ys = [x**3 - 2.0 * x + 1.0 for x in xs]
    c = Spline(CUBIC, xs, ys, option="b1e1", ends=(-2.0, 46.0))
    q = Spline(QUINTIC, xs, ys, option="b1e1b2e2", ends=(-2.0, 46.0, 0.0, 24.0))
    for t in (0.25, 1.3, 2.7, 3.8):
        expected = t**3 - 2.0 * t + 1.0
        assert c.Eval(t) == pytest.approx(expected, abs=1e-10)
        assert q.Eval(t) == pytest.approx(expected, abs=1e-10)
        assert c.Derivative(t) == pytest.approx(3.0 * t**2 - 2.0, abs=1e-9)
    assert "double" in save_text(c, "s.C")


def test_weighted_spline_fit_recovers_smooth_curve() -> None:
    centres = np.linspace(0.5, 19.5, 40)
    truth = 200.0 * np.exp(-0.15 * centres)
    errors = np.sqrt(truth)
    knots = knot_positions(centres, 6)
    mat = design_matrix(centres, knots, CUBIC)
    assert mat.shape == (40, 6)
    fitted = fit_spline(centres, truth, errors, knots, CUBIC)
    assert fitted.chi2 < 0.01
    rebuilt = Spline(CUBIC, knots, fitted.heights)
    assert rebuilt.Eval(5.0) == pytest.approx(200.0 * np.exp(-0.75), rel=1e-3)


def test_smoothers_approx_ksmooth_lowess_and_supsmu() -> None:
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    y = np.array([2.0, 3.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    cx, cy = collapse_ties(x, y, 1)
    assert len(cx) == 7 and cy[1] == pytest.approx(4.0)
    assert approx1(2.5, 0.0, cx, cy, 1, 0.0, 0.0) == pytest.approx(5.0)
    grid = spread(1.0, 7.0, 7)
    km = ksmooth(cx, cy, grid, 1, 2.5)
    assert km.shape == (7,)
    lo = lowess(cx, cy, 0.6, 0, 0.0)
    assert lo == pytest.approx(cy, abs=1e-10)
    w = np.ones_like(cx)
    sm, _ = smooth(cx, cy, w, 0.5, 1, 1e-12)
    assert len(sm) == len(cx)
    su = supsmu(cx, cy, w, 1, 0.0, 0.0)
    assert su == pytest.approx(cy, abs=1e-6)


def test_custom_error_type_seam_for_delaunay() -> None:
    class _CustomError(ValueError):
        pass

    use_error_type(_CustomError)
    try:
        surface = Delaunay([0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
        assert surface.triangles.shape == (0, 3)
    finally:
        use_error_type(TriangulationError)


def test_a_spline_is_restored_from_its_coefficients_without_working_them_out_again() -> None:
    xs, ys = [0.0, 1.0, 2.5, 4.0], [1.0, 3.0, 2.0, 5.0]
    for order in (CUBIC, QUINTIC):
        made = Spline(order, xs, ys, "b1e1", (0.5, -1.0))
        rows = [made.coefficients(i) for i in range(made.GetNp())]
        rows[1] = (*rows[1][:2], 7.0, *rows[1][3:])  # one set by hand, as SetPointCoeff does
        again = Spline.restored(
            order, rows, (made.xmin, made.xmax), conditions=made.conditions, ends=made.ends
        )
        assert [again.coefficients(i) for i in range(again.GetNp())] == rows
        assert (again.conditions, again.ends) == (made.conditions, (0.5, -1.0))
        assert (again.xmin, again.xmax, again.delta, again.kstep) == (0.0, 4.0, -1.0, False)
        assert again.Eval(3.0) == made.Eval(3.0)


#: What ROOT 6.40.04 gives on arm64, where every multiply-add of ``TSpline3`` is fused: the
#: ``b``, ``c`` and ``d`` of each knot, then the value and the slope at 1.234.
ROOTS_CUBICS = {
    "": (
        (-9.2423192830026242, 13.428374623302417, -4.577885623089335),
        (1.9276137920237957, 5.1881805017416127, -4.5778856230893314),
        (0.14207663105162155, -7.1721106805995847, 3.3759148369926812),
        (-4.4980979218034527, -2.1082384251105624, 3.3759148369926817),
        (5.0260819537395776, 1.1999999999999997, 0.21520618556701032),
        (1.4116967949334271, 3.5523559096708537),
    ),
    "b1e1": (
        (0.29999999999999999, -13.513964334705076, 13.819570187471424),
        (-0.9916213991769558, 11.361262002743484, -7.8328710054361617),
        (0.42477366255143989, -9.7874897119341568, 7.4758847736625498),
        (-3.7558024691358036, 1.4263374485596709, -0.085048010973936522),
        (-0.69999999999999996, 1.1999999999999997, -2.1666666666666674),
        (1.1174690526902602, 4.4414359264746217),
    ),
    "b2e2": (
        (-4.5652897509578549, 0.14999999999999977, 4.5609900489570032),
        (0.54057950191570825, 8.3597820881226053, -6.3894993732557577),
        (0.061703783524903383, -8.8918662196679428, 7.1369173052362687),
        (-3.4774744572158371, 1.8135097381864624, -0.60097492727401747),
        (-1.7212627713920823, 1.1999999999999997, 1.8331870061457418),
        (1.2995612946720945, 4.0028145221902944),
    ),
}


def test_a_cubic_spline_rounds_its_multiply_adds_as_root_does_on_arm64(monkeypatch) -> None:
    """Exact: an iteration that reads a spline's curvature turns on its last digit."""
    from pymaths import contraction

    monkeypatch.setattr(contraction, "CONTRACTS", True)
    xs, ys = [0.1, 0.7, 1.6, 2.1, 3.3], [1.3, -0.4, 2.2, 0.9, -1.7]
    for option, expected in ROOTS_CUBICS.items():
        spline = Spline(CUBIC, xs, ys, option, (0.3, -0.7))
        rows = [spline.coefficients(i)[2:5] for i in range(5)]
        assert (*rows, (spline.Eval(1.234), spline.Derivative(1.234))) == expected


def test_the_matrix_of_a_spline_fit_is_rounded_as_each_spline_of_it_is(monkeypatch) -> None:
    """The one pass over every column is a speed, and no approximation, fused or not."""
    from pymaths import contraction

    knots = np.array([0.25, 5.125, 10.0, 14.875, 19.75])
    centres = np.arange(0.25, 20.0, 0.5)
    for fuses in (True, False):
        monkeypatch.setattr(contraction, "CONTRACTS", fuses)
        for order in (CUBIC, QUINTIC):
            columns = [Spline(order, knots, unit).values(centres) for unit in np.eye(5)]
            assert np.array_equal(design_matrix(centres, knots, order), np.transpose(columns))
