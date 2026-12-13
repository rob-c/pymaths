"""``pymaths.rotations`` against ROOT 6.40.04's GenVector, run on an arm64 Mac.

``data/rotations.txt`` is what ROOT printed, in hexadecimal, for five sets of five numbers: the
numbers (``case``), and then a line for each rotation, boost, motion and plane made of them, in
each way ROOT keeps it. The first three are any numbers; the last two are turns by exactly half
a circle, where which way round an axis is depends on the last bit.
"""

from __future__ import annotations

import math
import platform
from collections.abc import Callable
from pathlib import Path

import pytest

from pymaths import rotations as by
from pymaths.contraction import CONTRACTS, fmuladd
from pymaths.rotations.matrices import _root
from pymaths.sincos import _together, sincos

#: The machine the numbers were printed on: there they are the same doubles.
ROOTS_MACHINE = CONTRACTS and platform.system() == "Darwin"
Case = dict[str, tuple[float, ...]]


def _cases() -> list[Case]:
    cases: list[Case] = []
    for line in (Path(__file__).parent / "data" / "rotations.txt").read_text().splitlines():
        name, *numbers = line.split()
        if name == "case":
            cases.append({})
        cases[-1][name] = tuple(float.fromhex(number) for number in numbers)
    return cases


CASES = _cases()


def _flat(value) -> tuple[float, ...]:
    """An axis and its angle, a vector or a number, as the numbers it is."""
    if isinstance(value, float):
        return (value,)
    return tuple(number for part in value for number in (part if isinstance(part, tuple)
                                                         else (part,)))  # fmt: skip


def _shift(r: Case) -> tuple[float, ...]:
    """The vector the case turns, which its motion shifts by."""
    return r["T"][3::4]


def _points(r: Case) -> tuple[tuple[float, float, float], ...]:
    f, t, p, u, _ = r["case"]
    x, y, z = _shift(r)
    return (x, y, z + 1), (t, p, f), (u, p, t + 1)


def _axial(r: Case, axis: int) -> tuple[int, float, float]:
    """A turn about an axis by the case's angle for it, as the cosine and the sine."""
    _, sine, cosine = by.about_one_axis(r["case"][axis])
    return axis, cosine, sine


def _half(r: Case, axis: int) -> tuple[int, float, float]:
    angle = math.atan2(*by.about_one_axis(r["case"][axis])[1:])
    return axis, *reversed(sincos(angle / 2))


def _axis_angle(r: Case, name: str):
    return r[name][:3], r[name][3]


def _speeds(r: Case) -> tuple[float, ...]:
    return 0.9 * math.sin(r["case"][3]), 0.9 * math.sin(r["case"][4]), 0.3


def _along(r: Case, axis: int) -> tuple[float, ...]:
    speed = _speeds(r)[axis]
    return by.boost_along(axis, speed, by.gamma_of(speed), (*r["case"][3:], r["case"][2], 9.0))


def _boost(r: Case):
    f, t, p, *_ = r["case"]
    return by.boost_numbers((0.5 * math.sin(f), 0.5 * math.cos(t), 0.5 * math.sin(p)))


def _four(r: Case) -> tuple[float, ...]:
    _, _, p, u, w = r["case"]
    return u, w, p, 9.0


def _nudged(r: Case) -> tuple[float, ...]:
    """The case's matrix moved off being a rotation."""
    u, w = r["case"][3:]
    return tuple(fmuladd(0.01, math.sin(fmuladd(float(at), u, w)), value)
                 for at, value in enumerate(r["e.m"]))  # fmt: skip


def _other(r: Case) -> tuple[float, ...]:
    _, t, _, _, w = r["case"]
    return 1.0, w, t


ONE_FROM_ANOTHER: dict[str, Callable] = {
    "e": lambda r: by.rectify_euler(*r["case"][:3]),
    "z": lambda r: by.rectify_zyx(*r["case"][:3]),
    "a": lambda r: (by.unit((*r["case"][3:], r["case"][2])), r["case"][1]),
    "e.m": lambda r: by.matrix_from_euler(*r["e"]),
    "e.q": lambda r: by.quaternion_from_euler(*r["e"]),
    "z.m": lambda r: by.matrix_from_zyx(*r["z"]),
    "z.q": lambda r: by.quaternion_from_zyx(*r["z"]),
    "q.m": lambda r: by.matrix_from_quaternion(r["m.q"]),
    "a.m": lambda r: by.matrix_from_axis_angle(*_axis_angle(r, "a")),
    "a.q": lambda r: by.quaternion_from_axis_angle(*_axis_angle(r, "a")),
    "x.m": lambda r: by.axial_matrix(*_axial(r, 0)),
    "y.m": lambda r: by.axial_matrix(*_axial(r, 1)),
    "zz.m": lambda r: by.axial_matrix(*_axial(r, 2)),
}
BACK_FROM_A_MATRIX: dict[str, Callable] = {
    "e.z": lambda r: by.zyx_from_matrix(r["e.m"]),
    "e.a": lambda r: by.axis_angle_from_quaternion(r["e.q"]),
    "z.a": lambda r: by.axis_angle_from_matrix(r["z.m"]),
    "z.e": lambda r: by.euler_from_matrix(r["z.m"]),
    "m.q": lambda r: by.quaternion_from_matrix(r["e.m"]),
    "m.a": lambda r: by.axis_angle_from_matrix(r["e.m"]),
    "q.a": lambda r: by.axis_angle_from_quaternion(r["m.q"]),
    "a.z": lambda r: by.zyx_from_matrix(r["a.m"]),
    "x.e": lambda r: by.euler_from_matrix(r["x.m"]),
}
PRODUCTS: dict[str, Callable] = {
    "m*o": lambda r: by.multiply_matrices(r["e.m"], r["z.m"]),
    "m*x": lambda r: by.multiply_axial(r["e.m"], *_axial(r, 0)),
    "m*y": lambda r: by.multiply_axial(r["e.m"], *_axial(r, 1)),
    "m*z": lambda r: by.multiply_axial(r["e.m"], *_axial(r, 2)),
    "q*o": lambda r: by.multiply_quaternions(r["m.q"], r["z.q"]),
    "q*x": lambda r: by.multiply_quaternion_axial(r["m.q"], *_half(r, 0)),
    "q*y": lambda r: by.multiply_quaternion_axial(r["m.q"], *_half(r, 1)),
    "q*z": lambda r: by.multiply_quaternion_axial(r["m.q"], *_half(r, 2)),
    "a*x": lambda r: by.multiply_axis_angle_axial(*_axis_angle(r, "a"), *_axial(r, 0)),
    "a*y": lambda r: by.multiply_axis_angle_axial(*_axis_angle(r, "a"), *_axial(r, 1)),
    "a*z": lambda r: by.multiply_axis_angle_axial(*_axis_angle(r, "a"), *_axial(r, 2)),
    "xy": lambda r: by.axial_product(*_axial(r, 0), *_axial(r, 1)),
    "xz": lambda r: by.axial_product(*_axial(r, 0), *_axial(r, 2)),
    "yx": lambda r: by.axial_product(*_axial(r, 1), *_axial(r, 0)),
    "yz": lambda r: by.axial_product(*_axial(r, 1), *_axial(r, 2)),
    "zx": lambda r: by.axial_product(*_axial(r, 2), *_axial(r, 0)),
    "zy": lambda r: by.axial_product(*_axial(r, 2), *_axial(r, 1)),
    "d": lambda r: by.quaternion_distance(r["m.q"], r["z.q"]),
    "rect": lambda r: by.rectify_matrix(_nudged(r)),
    "qrect": lambda r: by.rectify_quaternion((*r["case"][3:], r["case"][2], r["case"][1])),
}
WHAT_IS_TURNED: dict[str, Callable] = {
    "e.v": lambda r: by.turn(r["e.m"], _shift(r)),
    "m.iv": lambda r: by.turn(by.transposed(r["e.m"]), _shift(r)),
    "q.v": lambda r: by.turn_quaternion(r["m.q"], _shift(r)),
    "a.v": lambda r: by.turn_axis_angle(*_axis_angle(r, "a"), _shift(r)),
    "x.v": lambda r: by.turn_axial(*_axial(r, 0), _shift(r)),
    "y.v": lambda r: by.turn_axial(*_axial(r, 1), _shift(r)),
    "zz.v": lambda r: by.turn_axial(*_axial(r, 2), _shift(r)),
    "unit": lambda r: by.unit(_shift(r)),
    "cross": lambda r: by.cross(_shift(r), _other(r)),
}
SPACE_AND_TIME: dict[str, Callable] = {
    "B": lambda r: by.boost_matrix(_boost(r)),
    "Bv": lambda r: by.turn_lorentz(r["B"], _four(r)),
    "Bi": lambda r: by.turn_lorentz(by.boost_matrix(by.invert_boost(_boost(r))), r["Bv"]),
    "Bb": lambda r: by.boost_velocity(_boost(r)),
    "Br": lambda r: by.boost_matrix(by.boost_numbers(by.rectified_velocity(_boost(r)))),
    "bxv": lambda r: _along(r, 0),
    "byv": lambda r: _along(r, 1),
    "bzv": lambda r: _along(r, 2),
    "L": lambda r: by.multiply_lorentz(r["B"], by.lorentz_from_matrix(r["e.m"])),
    "Lv": lambda r: by.turn_lorentz(r["L"], _four(r)),
    "Li": lambda r: by.invert_lorentz(r["L"]),
}
MOTIONS: dict[str, Callable] = {
    "T": lambda r: by.joined(r["e.m"], _shift(r)),
    "TU": lambda r: by.multiply_affine(
        r["T"], by.joined(r["z.m"], (r["case"][2], *r["case"][:2]))),
    "Ti": lambda r: by.invert_affine(r["T"]),
    "Tp": lambda r: by.move(r["T"], _points(r)[0]),
    "Tb": lambda r: by.move_back(r["T"], _points(r)[0]),
    "A": lambda r: by.plane_from_points(*_points(r)),
    "N": lambda r: by.plane_from_normal(_shift(r), _points(r)[0]),
    "TA": lambda r: by.move_plane(r["T"], r["A"]),
    "Ad": lambda r: by.plane_distance(r["A"], (1.0, 2.0, 3.0)),
    "off": lambda r: by.align(_points(r), tuple(_points(r)[at] for at in (1, 0, 2))).motion,
}  # fmt: skip


def _agrees(name: str, made: Callable, case: Case) -> None:
    got = _flat(made(case))
    if ROOTS_MACHINE:
        assert got == case[name], name
    else:
        # Another C library's sines, and a machine that rounds a product and then a sum, part
        # from ROOT's on arm64 by a few units in the last place of the largest term.
        assert got == pytest.approx(case[name], rel=1e-12, abs=1e-12), name


@pytest.mark.parametrize("table", [ONE_FROM_ANOTHER, BACK_FROM_A_MATRIX, PRODUCTS, WHAT_IS_TURNED,
                                   SPACE_AND_TIME, MOTIONS])  # fmt: skip
@pytest.mark.parametrize("case", CASES[:3])
def test_rotations_boosts_and_motions_are_roots(table, case):
    for name, made in table.items():
        _agrees(name, made, case)


@pytest.mark.skipif(not ROOTS_MACHINE, reason="which way round half a turn is hangs on one bit")
@pytest.mark.parametrize("case", CASES[3:])
def test_half_a_turn_goes_round_the_way_roots_does(case):
    for table in (ONE_FROM_ANOTHER, BACK_FROM_A_MATRIX, PRODUCTS, WHAT_IS_TURNED):
        for name, made in table.items():
            _agrees(name, made, case)


def test_dividing_by_nought_is_cs():
    assert by.quotient(1.0, 2.0) == 0.5
    assert by.quotient(1.0, 0.0) == math.inf
    assert by.quotient(1.0, -0.0) == -math.inf
    assert math.isnan(by.quotient(0.0, 0.0))


def test_a_vector_of_no_length_has_no_direction():
    assert by.unit((0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)


def test_an_angle_is_brought_into_one_turn():
    assert by.principal(1.0) == 1.0
    # Half a turn the other way is outside, but the turn ROOT adds to it is by this sum none.
    assert by.principal(-math.pi) == -math.pi
    assert by.principal(7.0) == pytest.approx(7.0 - 2 * math.pi)
    assert by.turned_about(7.0) == pytest.approx(7.0 - 2 * math.pi)
    assert math.isnan(by.principal(math.inf))


def test_eulers_polar_angle_is_folded_and_the_azimuths_turned_for_it():
    assert by.rectify_euler(0.1, 2 * math.pi + 1.0, 0.2) == pytest.approx((0.1, 1.0, 0.2))
    folded = by.rectify_euler(0.1, -1.0, 0.2)
    assert folded == pytest.approx((0.1 - math.pi, 1.0, 0.2 - math.pi))


def test_the_middle_angle_about_y_is_folded_into_half_a_turn():
    assert by.rectify_zyx(0.1, 0.5, 0.2) == (0.1, 0.5, 0.2)
    assert by.rectify_zyx(0.1, 2.0, 0.2) == pytest.approx(
        (0.1 - math.pi, math.pi - 2.0, 0.2 - math.pi))  # fmt: skip


def test_an_axis_and_an_angle_are_put_right():
    assert by.rectify_axis_angle((0.0, 0.0, 0.0), 3.0) == ((0.0, 0.0, 1.0), 0.0)
    # ROOT divides by the square of the length, so an axis of length two becomes one of a half.
    assert by.rectify_axis_angle((0.0, 2.0, 0.0), 1.0) == ((0.0, 0.5, 0.0), 1.0)
    assert by.rectify_axis_angle((1.0, 0.0, 0.0), 8.0)[1] == pytest.approx(8.0 - 2 * math.pi)
    assert by.rectify_axis_angle((1.0, 0.0, 0.0), -8.0)[1] == pytest.approx(2 * math.pi - 8.0)


def test_no_turn_at_all_is_about_z_or_any_axis():
    assert by.multiply_axis_angle_axial((0.0, 0.0, 1.0), 0.0, 0, 1.0, 0.0) == (
        (0.0, 0.0, 1.0), 0.0)  # fmt: skip
    assert by.axis_angle_from_matrix(by.IDENTITY) == ((0.0, 0.0, 0.0), 0.0)


@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_the_quaternion_of_half_a_turn_is_found_from_the_number_that_is_largest(axis):
    matrix = by.matrix_from_quaternion((0.0, *axis))
    assert by.quaternion_from_matrix(matrix) == (0.0, *axis)


def test_a_quaternion_over_one_has_no_angle():
    axis, angle = by.axis_angle_from_quaternion((-2.0, 0.0, 0.0, 1.0))
    assert axis == (0.0, 0.0, -1.0)
    assert math.isnan(angle)


def test_eulers_angles_at_the_poles_are_one_angle_between_the_two():
    upright = by.matrix_from_euler(0.5, 0.0, 0.25)
    assert by.euler_from_matrix(upright) == pytest.approx((0.375, 0.0, 0.375))
    below = (math.cos(0.5), math.sin(0.5), 0.0, math.sin(0.5), -math.cos(0.5), 0.0, 0.0, 0.0, -1.0)
    phi, theta, psi = by.euler_from_matrix(below)
    assert theta == math.pi
    assert by.matrix_from_euler(phi, theta, psi) == pytest.approx(below, abs=1e-15)


@pytest.mark.parametrize("sine", [1.0, -1.0])
def test_the_angles_about_z_y_and_x_where_two_of_the_axes_fall_together(sine):
    matrix = by.matrix_from_zyx(0.5, sine * math.pi / 2, 0.25)
    assert matrix[2] == sine
    found = by.zyx_from_matrix(matrix)
    assert by.matrix_from_zyx(*found) == pytest.approx(matrix, abs=1e-15)


def test_the_root_of_a_negative_number_is_not_one():
    assert math.isnan(_root(-1.0))


def test_nothing_is_boosted_to_the_speed_of_light():
    assert by.boost_numbers((0.6, 0.8, 0.1)) is None
    assert by.gamma_of(-1.0) is None
    assert by.boost_numbers((0.0, 0.0, 0.0)) == by.AT_REST
    fast = (*by.AT_REST[:3], 3.0, *by.AT_REST[4:6], 4.0, 1.0, 0.0, 1.0)
    assert by.rectified_velocity(fast) == pytest.approx((0.6, 0.8, 0.0))


def test_a_motion_that_flattens_space_cannot_be_undone():
    assert by.invert_affine((0.0,) * 12) is None


def test_points_in_a_line_say_nothing_of_how_to_turn():
    line = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)
    corner = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    found = by.align(line, corner)
    assert found.flat
    assert found.motion == by.joined(by.IDENTITY, (0.0, 0.0, 0.0))
    assert not by.align(corner, corner).unequal
    assert by.align(corner, ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))).unequal


def test_the_point_of_a_plane_nearest_to_another_is_in_the_plane():
    plane = by.plane_from_points((1.0, 2.0, 3.0), (-2.0, -1.0, 4.0), (-1.0, 3.0, 2.0))
    point = by.projected(plane, (5.0, -3.0, 0.5))
    assert by.plane_distance(plane, point) == pytest.approx(0.0, abs=1e-14)
    assert by.normalised_plane((0.0, 0.0, 0.0, 3.0)) == (0.0, 0.0, 0.0, 0.0)


def test_a_c_library_without_the_pair_is_asked_for_each():
    assert _together(object())(0.5) == (math.sin(0.5), math.cos(0.5))


def test_the_pair_is_asked_for_at_once_where_there_is_a_function_for_it():
    class Pair:
        sine, cosine = 1.0, 2.0

    def stret(angle):
        return Pair

    library = type("Library", (), {"__sincos_stret": staticmethod(stret)})
    assert _together(library)(0.5) == (1.0, 2.0)
