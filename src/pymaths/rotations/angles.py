"""Angles brought into the ranges that name a rotation once."""

from __future__ import annotations

import math

from ..contraction import fmuladd
from ..sincos import sincos
from .arithmetic import Three, dot, quotient, scaled

__all__ = [
    "about_one_axis", "principal", "rectify_axis_angle", "rectify_euler", "rectify_zyx",
    "turned_about",
]  # fmt: skip

TWO_PI = 2 * math.pi
HALF_PI = math.pi / 2


def _floor(value: float) -> float:
    """The whole number below, as C's ``floor`` has it: an infinity is its own."""
    return float(math.floor(value)) if math.isfinite(value) else value


def principal(angle: float) -> float:
    """The angle in ``(-pi, pi]``, left as it is if it is there already."""
    if -math.pi < angle <= math.pi:
        return angle
    return fmuladd(-(_floor(angle / TWO_PI + 0.5) * 2.0), math.pi, angle)


def turned_about(angle: float) -> float:
    """The angle of a turn about one axis in ``[-pi, pi)``, by the whole turns it is."""
    turns = angle / TWO_PI
    return TWO_PI * (turns + _floor(0.5 - turns))


def about_one_axis(angle: float) -> Three:
    """The angle a turn about one axis keeps, its sine and its cosine: those of the angle once it
    is brought into one turn, where it was not."""
    if abs(angle) >= math.pi:
        angle = turned_about(angle)
    return angle, *sincos(angle)


def _folded(theta: float) -> tuple[float, float]:
    """A polar angle in ``[0, pi]``, and what the two azimuths turn by for it to be there."""
    if 0 <= theta <= math.pi:
        return theta, 0.0
    within = fmuladd(-(_floor(theta / TWO_PI) * 2.0), math.pi, theta)
    return (within, 0.0) if within <= math.pi else (TWO_PI - within, math.pi)


def rectify_euler(phi: float, theta: float, psi: float) -> Three:
    """Euler's angles ``phi, theta, psi`` with theta in ``[0, pi]``, the others in ``(-pi, pi]``."""
    theta, turn = _folded(theta)
    return principal(phi + turn), theta, principal(psi + turn)


def rectify_zyx(phi: float, theta: float, psi: float) -> Three:
    """The angles about z, y and x, with the one about y in ``[-pi/2, pi/2]``."""
    above = theta + HALF_PI
    folded, turn = _folded(above)
    if folded != above:
        theta = folded - HALF_PI
    return principal(phi + turn), theta, principal(psi + turn)


def rectify_axis_angle(axis: Three, angle: float) -> tuple[Three, float]:
    """An axis and an angle put right: the angle into ``(-pi, pi]``, the axis divided by its
    length *squared*, which is what ROOT divides by and is right for an axis already at unit
    length up to its rounding. An axis of no length is z, not turned about."""
    squared = dot(axis[0], axis[0], axis[1], axis[1], axis[2], axis[2])
    if squared == 0:
        return (0.0, 0.0, 1.0), 0.0
    axis = scaled(axis, quotient(1.0, squared))
    if -math.pi < angle <= math.pi:
        return axis, angle
    if angle > 0:
        return axis, fmuladd(-TWO_PI, float(int((angle + math.pi) / TWO_PI)), angle)
    return axis, fmuladd(TWO_PI, float(int(-(angle - math.pi) / TWO_PI)), angle)
