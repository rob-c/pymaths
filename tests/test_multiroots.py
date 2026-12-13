"""The multidimensional root finders, with the iterations and digits of ROOT 6.40.04's GSL."""

from __future__ import annotations

import numpy as np
import pytest

from pymaths import contraction, multiroots
from pymaths.multiroots import Hybrid, Newton, NoProgress, Singular, solver


def valley(x):
    return np.array([1.0 - x[0], 10.0 * (x[1] - x[0] * x[0])])


def valley_slopes(x):
    return np.array([[-1.0, 0.0], [-20.0 * x[0], 10.0]])


def circle(x):
    return np.array([x[0] * x[0] + x[1] * x[1] - 4.0, np.exp(x[0]) + x[1] - 1.0])


def circle_slopes(x):
    return np.array([[2 * x[0], 2 * x[1]], [np.exp(x[0]), 1.0]])


def solved(method, close=1e-9, most=100):
    """``GSLMultiRootFinder::Solve``'s loop: how many steps until the functions are nothing."""
    for count in range(1, most + 1):
        method.iterate()
        if np.abs(method.f).sum() < close:
            return count
    return 0


@pytest.mark.parametrize(
    ("name", "steps"),
    [("hybrids", (19, 4)), ("hybrid", (8, 4)), ("dnewton", (3, 3)), ("broyden", (5, 4))],
)
def test_each_method_takes_the_steps_gsls_does(name, steps):
    first = solver(name, valley, [-1.0, -1.0])
    second = solver(name, circle, [1.0, -1.7])
    assert (solved(first), solved(second)) == steps
    assert first.x == pytest.approx([1.0, 1.0], abs=1e-9)
    assert second.x == pytest.approx([1.004168738, -1.729637287], abs=1e-9)


def test_the_hybrid_ends_on_the_very_digits_of_gsls(monkeypatch):
    """Rounding as ROOT does on the arm64 Mac that printed them, whichever machine this is."""
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    method = solver("hybrids", valley, [-1.0, -1.0])
    assert solved(method, 1e-6) == 19
    assert method.f[1] == pytest.approx(2.61797250545e-10, abs=1e-14)
    assert np.abs(method.dx).max() < 1e-2


@pytest.mark.parametrize(
    ("name", "start", "steps"),
    [("hybrids", -2.5, 12), ("hybrid", -2.5, 15), ("broyden", -2.5, 9),
     ("hybridsj", -1.0, 12), ("hybridsj", -2.5, 12), ("hybridj", -1.0, 7), ("hybridj", -2.5, 15),
     ("newton", -1.0, 2), ("gnewton", -1.0, 10), ("gnewton", -2.5, 4)],
)  # fmt: skip
def test_a_start_further_off_takes_gsls_steps_too(name, start, steps):
    """With failed steps, new Jacobians and shortened steps on the way."""
    assert solved(solver(name, valley, [start, 2.0], valley_slopes)) == steps


def test_the_callers_slopes_lead_where_measured_ones_do():
    for name in ("hybridsj", "hybridj", "newton", "gnewton"):
        assert solved(solver(name, valley, [-1.0, -1.0], valley_slopes)) > 0
        method = solver(name, circle, [1.0, -1.7], circle_slopes)
        assert solved(method) > 0
        assert method.x == pytest.approx([1.004168738, -1.729637287], abs=1e-9)


def test_a_damped_newton_shortens_the_step_that_overshoots():
    far, slopes = (lambda x: np.arctan(5 * x)), (lambda x: np.diag(5 / (1 + 25 * x * x)))
    damped, plain = Newton(far, [1.5], slopes, damped=True), Newton(far, [1.5], slopes)
    plain.iterate()
    assert abs(plain.x[0]) > 1.5
    assert solved(damped, 1e-9)
    assert damped.x == pytest.approx([0.0], abs=1e-9)


def test_broyden_shortens_its_step_and_then_measures_again():
    method = solver("broyden", lambda x: np.arctan(5 * x), [1.5])
    assert solved(method) > 0
    assert method.x == pytest.approx([0.0], abs=1e-9)
    # a slope whose sign was wrong leads away however short the step is
    method = solver("broyden", lambda x: x - 1.0, [3.0])
    method.inverse = -method.inverse
    method.iterate()
    assert method.x == pytest.approx([1.0], abs=1e-6)


def test_functions_with_no_root_are_given_up_after_ten_steps_to_no_purpose():
    method = Hybrid(lambda x: 1.0 + x * x, [0.3, 0.4])
    with pytest.raises(NoProgress, match="not making any progress"):
        solved(method)


def test_a_coordinate_nothing_depends_on_is_refused_at_once():
    with pytest.raises(Singular, match="depends on one of the coordinates"):
        Hybrid(lambda x: np.array([x[0], 2 * x[0]]), [1.0, 1.0])


def test_a_jacobian_that_will_not_solve_gives_a_step_that_is_no_number():
    method = Newton(lambda x: np.array([x[0] + x[1], x[0] + x[1]]), [1.0, 2.0])
    with np.errstate(invalid="ignore"):
        method.iterate()
    assert np.isnan(method.x).all()


def test_a_step_in_a_flat_direction_is_newtons_cut_to_the_region():
    method = Hybrid(lambda x: np.array([x[0] - 1.0]), [3.0])
    method.matrix, method.region = np.array([[0.0]]), 0.5
    assert np.isnan(method._step()).all()  # no descent either: there is nowhere to go
    method = Hybrid(lambda x: np.array([x[0] - 1.0]), [0.0])
    assert method.region == 100.0


def test_a_system_is_solved_from_the_largest_pivot_of_each_column():
    matrix = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [4.0, 0.0, 2.0]])
    assert multiroots._inverse(matrix) @ matrix == pytest.approx(np.eye(3), abs=1e-15)
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        multiroots._inverse(np.array([[1.0, 2.0], [2.0, 4.0]]))
    assert np.isnan(multiroots._solved(np.zeros((2, 2)), np.ones(2))).all()
