"""Rotations as quaternions ``(u, i, j, k)``, with ``u`` the cosine of half the angle."""

from __future__ import annotations

import math

from ..sincos import sincos
from .arithmetic import Four, Three, cross, dot, quotient, scaled, unit

__all__ = [
    "multiply_axis_angle_axial", "multiply_quaternion_axial", "multiply_quaternions",
    "quaternion_distance", "rectify_quaternion", "turn_axis_angle", "turn_quaternion",
]  # fmt: skip

#: For a quaternion times a turn about an axis, what each of its four numbers is mixed with,
#: and the sign of that.
PARTNERS = (
    ((1, -1.0), (0, 1.0), (3, 1.0), (2, -1.0)),
    ((2, -1.0), (3, -1.0), (0, 1.0), (1, 1.0)),
    ((3, -1.0), (2, 1.0), (1, -1.0), (0, 1.0)),
)


def multiply_quaternions(p: Four, q: Four) -> Four:
    """Hamilton's product ``p q``: the turn ``q`` and then the turn ``p``."""
    u, i, j, k = p
    return (dot(u, q[0], -i, q[1], -j, q[2], -k, q[3]), dot(u, q[1], i, q[0], j, q[3], -k, q[2]),
            dot(u, q[2], -i, q[3], j, q[0], k, q[1]),
            dot(u, q[3], i, q[2], -j, q[1], k, q[0]))  # fmt: skip


def multiply_quaternion_axial(q: Four, axis: int, c: float, s: float) -> Four:
    """``q`` times a turn about one axis, given the cosine and the sine of half its angle."""
    u, i, j, k = (dot(value, c, sign * q[other], s)
                  for value, (other, sign) in zip(q, PARTNERS[axis], strict=True))  # fmt: skip
    return u, i, j, k


def rectify_quaternion(q: Four) -> Four:
    """The quaternion at unit length, with a ``u`` that is not negative."""
    u, i, j, k = q if not q[0] < 0 else (-q[0], -q[1], -q[2], -q[3])
    factor = quotient(1.0, math.sqrt(dot(u, u, i, i, j, j, k, k)))
    return u * factor, i * factor, j * factor, k * factor


def quaternion_distance(p: Four, q: Four) -> float:
    """Half the angle of the turn between two rotations."""
    chord = abs(dot(p[0], q[0], p[1], q[1], p[2], q[2], p[3], q[3]))
    return math.acos(min(chord, 1.0))


def turn_quaternion(q: Four, v: Three) -> Three:
    """The vector turned by the quaternion."""
    u, i, j, k = q
    alpha = dot(u, u, -i, i, -j, j, -k, k)
    along = 2 * dot(i, v[0], j, v[1], k, v[2])
    twice = 2 * u
    x, y, z = cross((i, j, k), v)
    return (dot(alpha, v[0], twice, x, along, i), dot(alpha, v[1], twice, y, along, j),
            dot(alpha, v[2], twice, z, along, k))  # fmt: skip


def turn_axis_angle(axis: Three, angle: float, v: Three) -> Three:
    """The vector turned about an axis by an angle: Rodrigues' formula."""
    s, c = sincos(angle)
    along = dot(axis[0], v[0], axis[1], v[1], axis[2], v[2]) * (1 - c)
    x, y, z = cross(axis, v)
    return (dot(c, v[0], along, axis[0], s, x), dot(c, v[1], along, axis[1], s, y),
            dot(c, v[2], along, axis[2], s, z))  # fmt: skip


def multiply_axis_angle_axial(axis: Three, angle: float, about: int, c: float,
                              s: float) -> tuple[Three, float]:  # fmt: skip
    """The axis and the angle of a turn times one about the axis ``about``, whose cosine and
    sine are given: the half angle's are found from them, so the sine's sign is all it says."""
    half, whole = sincos(angle / 2)
    q = (whole, half * axis[0], half * axis[1], half * axis[2])
    c = max(-1.0, min(1.0, c))
    sine = math.sqrt(0.5 * (1 - c))
    u, i, j, k = multiply_quaternion_axial(q, about, math.sqrt(0.5 * (1 + c)),
                                           -sine if s < 0 else sine)  # fmt: skip
    length = min(math.sqrt(dot(i, i, j, j, k, k)), 1.0)
    if length == 0:
        return (0.0, 0.0, 1.0), 0.0
    sign = -1.0 if u < 0 else 1.0
    return unit(scaled((sign * i, sign * j, sign * k), 1.0 / length)), 2 * math.asin(length)
