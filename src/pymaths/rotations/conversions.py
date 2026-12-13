"""One rotation written another way: a matrix, a quaternion, an axis and an angle, Euler's
angles, and the angles about z, y and x - each from each as ROOT goes between them, so that
what is lost on the way is what ROOT loses.
"""

from __future__ import annotations

import math

from ..sincos import sincos
from .angles import HALF_PI, rectify_axis_angle, rectify_euler, rectify_zyx
from .arithmetic import Four, Matrix, Three, dot, unit
from .quaternions import rectify_quaternion

__all__ = [
    "axis_angle_from_matrix", "axis_angle_from_quaternion", "euler_from_matrix",
    "matrix_from_axis_angle", "matrix_from_euler", "matrix_from_quaternion", "matrix_from_zyx",
    "quaternion_from_axis_angle", "quaternion_from_euler", "quaternion_from_matrix",
    "quaternion_from_zyx", "zyx_from_matrix",
]  # fmt: skip

#: Under which the differences across a matrix's diagonal name no axis.
NO_AXIS = 8.0 * 2.0**-52


def matrix_from_quaternion(q: Four) -> Matrix:
    """The matrix of a quaternion, its ten products rounded before they are added."""
    u, i, j, k = q
    uu, ui, uj, uk = u * u, u * i, u * j, u * k
    ii, ij, ik = i * i, i * j, i * k
    jj, jk, kk = j * j, j * k, k * k
    return (uu + ii - jj - kk, 2 * (ij - uk), 2 * (uj + ik),
            2 * (ij + uk), uu - ii + jj - kk, 2 * (jk - ui),
            2 * (ik - uj), 2 * (jk + ui), uu - ii - jj + kk)  # fmt: skip


def matrix_from_axis_angle(axis: Three, angle: float) -> Matrix:
    """The matrix of a turn about an axis."""
    s, c = sincos(angle)
    x, y, z = axis
    tx, ty, tz = (1.0 - c) * x, (1.0 - c) * y, (1.0 - c) * z
    return (dot(tx, x, 1.0, c), dot(tx, y, -s, z), dot(tx, z, s, y),
            dot(ty, x, s, z), dot(ty, y, 1.0, c), dot(ty, z, -s, x),
            dot(tz, x, -s, y), dot(tz, y, s, x), dot(tz, z, 1.0, c))  # fmt: skip


def matrix_from_euler(phi: float, theta: float, psi: float) -> Matrix:
    """The matrix of Euler's angles, in Goldstein's convention."""
    sf, cf = sincos(phi)
    st, ct = sincos(theta)
    sp, cp = sincos(psi)
    return (dot(cp, cf, -(sp * ct), sf), dot(cp, sf, sp * ct, cf), sp * st,
            dot(-sp, cf, -(cp * ct), sf), dot(-sp, sf, cp * ct, cf), cp * st,
            st * sf, -st * cf, ct)  # fmt: skip


def matrix_from_zyx(phi: float, theta: float, psi: float) -> Matrix:
    """The matrix of turns about z by phi, then y by theta, then x by psi."""
    sf, cf = sincos(phi)
    st, ct = sincos(theta)
    sp, cp = sincos(psi)
    return (ct * cf, -ct * sf, st,
            dot(cp, sf, sp * st, cf), dot(cp, cf, -(sp * st), sf), -sp * ct,
            dot(sp, sf, -(cp * st), cf), dot(sp, cf, cp * st, sf), cp * ct)  # fmt: skip


def quaternion_from_matrix(m: Matrix) -> Four:
    """The quaternion of a matrix, found from the largest of its four numbers."""
    xx, xy, xz, yx, yy, yz, zx, zy, zz = m
    sums = (xx + yy + zz, xx - yy - zz, -xx + yy - zz, -xx - yy + zz)
    most = max(range(4), key=sums.__getitem__)
    a, b, c = zy - yz, xz - zx, yx - xy
    d, e, f = xy + yx, xz + zx, yz + zy
    largest = 0.5 * math.sqrt(1 + sums[most])
    factor = 0.25 / largest
    u, i, j, k = (factor * value
                  for value in ((0.0, a, b, c), (a, 0.0, d, e), (b, d, 0.0, f),
                                (c, e, f, 0.0))[most])  # fmt: skip
    at = [u, i, j, k]
    at[most] = largest
    return rectify_quaternion((at[0], at[1], at[2], at[3]))


def quaternion_from_axis_angle(axis: Three, angle: float) -> Four:
    """The quaternion of a turn about an axis."""
    s, c = sincos(angle / 2)
    return c, s * axis[0], s * axis[1], s * axis[2]


def quaternion_from_euler(phi: float, theta: float, psi: float) -> Four:
    """The quaternion of Euler's angles."""
    plus, minus = (phi + psi) / 2, (phi - psi) / 2
    (s, c), (sp, cp), (sm, cm) = sincos(theta / 2), sincos(plus), sincos(minus)
    return c * cp, -s * cm, -s * sm, -c * sp


def quaternion_from_zyx(phi: float, theta: float, psi: float) -> Four:
    """The quaternion of the angles about z, y and x."""
    sf, cf = sincos(phi / 2)
    st, ct = sincos(theta / 2)
    sp, cp = sincos(psi / 2)
    return (dot(cf * cp, ct, -(sf * sp), st), dot(sf * cp, st, cf * sp, ct),
            dot(cf * cp, st, -(sf * sp), ct), dot(sf * cp, ct, cf * sp, st))  # fmt: skip


def axis_angle_from_quaternion(q: Four) -> tuple[Three, float]:
    """The axis and the angle of a quaternion, the angle not more than half a turn; one whose
    ``u`` is over one has none, and it is not a number."""
    u, i, j, k = q if q[0] >= 0 else (-q[0], -q[1], -q[2], -q[3])
    return unit((i, j, k)), 2.0 * math.acos(u) if u <= 1 else math.nan


def axis_angle_from_matrix(m: Matrix) -> tuple[Three, float]:
    """The axis and the angle of a matrix, from what it has across its diagonal; where that is
    nothing - no turn, or half of one - by way of the quaternion."""
    x, y, z = m[7] - m[5], m[2] - m[6], m[3] - m[1]
    if max(abs(x), abs(y), abs(z)) < NO_AXIS:
        return axis_angle_from_quaternion(quaternion_from_matrix(m))
    cosine = (m[0] + m[4] + m[8] - 1.0) / 2.0
    return rectify_axis_angle(unit((x, y, z)), math.acos(max(-1.0, min(1.0, cosine))))


def euler_from_matrix(m: Matrix) -> Three:
    """Euler's angles of a matrix, each from the elements that know it best."""
    cosine = max(-1.0, min(1.0, m[8]))
    plus = math.atan2(m[1] - m[3], m[0] + m[4]) if cosine > -1 else 0.0
    minus = math.atan2(-m[1] - m[3], m[0] - m[4]) if cosine < 1 else 0.0
    psi, phi = _settled(plus, minus, (m[2], m[6], m[5], -m[7]))
    return rectify_euler(phi, math.acos(cosine), psi)


def zyx_from_matrix(m: Matrix) -> Three:
    """The angles about z, y and x of a matrix."""
    sine = max(-1.0, min(1.0, m[2]))
    plus = math.atan2(m[3] + m[7], m[4] - m[6]) if sine > -1 else 0.0
    minus = math.atan2(m[7] - m[3], m[4] + m[6]) if sine < 1 else 0.0
    psi, phi = _settled(plus, minus, (-m[5], -m[1], m[8], m[0]))
    return rectify_zyx(phi, math.asin(sine), psi)


def _settled(plus: float, minus: float, signs: tuple[float, ...]) -> tuple[float, float]:
    """Psi and phi from their sum and their difference, which leave half a turn of both open:
    the largest of four elements, which have the signs of psi's sine, phi's sine, psi's cosine
    and phi's cosine, says whether to take it."""
    psi, phi = 0.5 * (plus + minus), 0.5 * (plus - minus)
    largest = max(range(4), key=lambda at: abs(signs[at]))
    angle = phi if largest % 2 else psi
    said = angle if largest < 2 else HALF_PI - abs(angle)
    if signs[largest] * math.copysign(1.0, said) < 0 and said != 0:
        return _opposite(psi), _opposite(phi)
    return psi, phi


def _opposite(angle: float) -> float:
    return angle - math.pi if angle > 0 else angle + math.pi
