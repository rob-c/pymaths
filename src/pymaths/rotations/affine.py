"""A rotation and then a shift, as twelve numbers ``xx xy xz dx yx yy yz dy zx zy zz dz``, and
planes, as the four of ``a x + b y + c z + d = 0``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from ..contraction import fmuladd
from .arithmetic import Four, Matrix, Three, cross, dot, quotient, transposed, unit
from .matrices import IDENTITY, multiply_matrices, turn

__all__ = [
    "Affine", "Aligned", "align", "invert_affine", "joined", "move", "move_back", "move_plane",
    "multiply_affine", "normalised_plane", "plane_distance", "plane_from_normal",
    "plane_from_points", "projected", "separated",
]  # fmt: skip

Affine = tuple[float, float, float, float, float, float, float, float, float, float, float, float]
#: How far apart the angle two axes make may be before and after, and how near nothing.
ANGLE_TOLERANCE = 0.000001


def joined(m: Matrix, d: Three) -> Affine:
    """The twelve numbers of the rotation ``m`` and then the shift ``d``."""
    return (m[0], m[1], m[2], d[0], m[3], m[4], m[5], d[1], m[6], m[7], m[8], d[2])


def separated(t: Affine) -> tuple[Matrix, Three]:
    """The rotation and the shift of the twelve numbers."""
    return (t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]), (t[3], t[7], t[11])


def move(t: Affine, p: Three) -> Three:
    """The point ``p`` turned and shifted."""
    m, d = separated(t)
    x, y, z = turn(m, p)
    return x + d[0], y + d[1], z + d[2]


def move_back(t: Affine, p: Three) -> Three:
    """The point that :func:`move` takes to ``p``, by the transpose: a rotation's inverse."""
    m, d = separated(t)
    return turn(transposed(m), (p[0] - d[0], p[1] - d[1], p[2] - d[2]))


def multiply_affine(a: Affine, b: Affine) -> Affine:
    """What ``b`` does and then what ``a`` does."""
    m, d = separated(b)
    return joined(multiply_matrices(separated(a)[0], m), move(a, d))


def invert_affine(t: Affine) -> Affine | None:
    """What undoes it, by the cofactors, so that it need not be a rotation; none where the
    determinant is nothing."""
    m, d = separated(t)
    minors = _minors(m)
    det = dot(m[2], minors[2], 1.0, dot(m[0], minors[0], -m[1], minors[1]))
    if det == 0:
        return None
    share = 1.0 / det
    xx, xy, xz, yx, yy, yz, zx, zy, zz = (value * share for value in minors)
    x, y, z = d
    return (xx, -yx, zx, dot(-xx, x, yx, y, -zx, z), -xy, yy, -zy, dot(xy, x, -yy, y, zy, z),
            xz, -yz, zz, dot(-xz, x, yz, y, -zz, z))  # fmt: skip


def _minors(m: Matrix) -> Matrix:
    """The nine determinants that are left of a matrix by taking out a row and a column."""
    xx, xy, xz, yx, yy, yz, zx, zy, zz = m
    return (dot(yy, zz, -yz, zy), dot(yx, zz, -yz, zx), dot(yx, zy, -yy, zx),
            dot(xy, zz, -xz, zy), dot(xx, zz, -xz, zx), dot(xx, zy, -xy, zx),
            dot(xy, yz, -xz, yy), dot(xx, yz, -xz, yx), dot(xx, yy, -xy, yx))  # fmt: skip


class Aligned(NamedTuple):
    """What :func:`align` found, and whether the angles its axes make are the same."""

    motion: Affine
    flat: bool
    unequal: bool


def align(before: tuple[Three, Three, Three], after: tuple[Three, Three, Three]) -> Aligned:
    """The motion that takes three points to three others: the first to the first, the line to
    the second onto the line to the second, and the plane of the three onto the plane.

    Points in a line name no plane (``flat``), and then nothing is moved.
    """
    x1, y1, cosine1 = _axes(before)
    x2, y2, cosine2 = _axes(after)
    if min(abs(1.0 - cosine1), abs(1.0 - cosine2)) <= ANGLE_TOLERANCE:
        return Aligned(joined(IDENTITY, (0.0, 0.0, 0.0)), True, False)
    m = _taking(_frame(x1, y1), _frame(x2, y2))
    (x, y, z), to = before[0], after[0]
    shift = (_left(to[0], m[:3], x, y, z), _left(to[1], m[3:6], x, y, z),
             _left(to[2], m[6:], x, y, z))  # fmt: skip
    return Aligned(joined(m, shift), False, abs(cosine1 - cosine2) > ANGLE_TOLERANCE)


def _axes(points: tuple[Three, Three, Three]) -> tuple[Three, Three, float]:
    """The directions from the first point to the others, and the cosine between them."""
    x, y = _direction(points[0], points[1]), _direction(points[0], points[2])
    return x, y, dot(x[0], y[0], x[1], y[1], x[2], y[2])


def _direction(start: Three, end: Three) -> Three:
    return unit((end[0] - start[0], end[1] - start[1], end[2] - start[2]))


def _frame(x: Three, y: Three) -> tuple[Three, Three, Three]:
    z = unit(cross(x, y))
    return x, cross(z, x), z


def _taking(one: tuple[Three, Three, Three], other: tuple[Three, Three, Three]) -> Matrix:
    """The matrix that takes the frame ``one`` to the frame ``other``."""
    x, y, z = one
    xx, xy, xz, yx, yy, yz, zx, zy, zz = _minors((*x, *y, *z))
    (a, b, c), (d, e, f), (g, h, i) = zip(*other, strict=True)
    return (*_row(a, b, c, (xx, yx, zx, xy, yy, zy, xz, yz, zz)),
            *_row(d, e, f, (xx, yx, zx, xy, yy, zy, xz, yz, zz)),
            *_row(g, h, i, (xx, yx, zx, xy, yy, zy, xz, yz, zz)))  # fmt: skip


def _row(a: float, b: float, c: float, m: Matrix) -> Three:
    """A row of the new frame's components times the cofactors of the old one."""
    return (dot(a, m[0], b, -m[1], c, m[2]), dot(a, -m[3], b, m[4], c, -m[5]),
            dot(a, m[6], b, -m[7], c, m[8]))  # fmt: skip


def _left(to: float, row: tuple[float, ...], x: float, y: float, z: float) -> float:
    """What is still to go to ``to`` once a point has been turned."""
    return fmuladd(-row[2], z, fmuladd(-row[1], y, fmuladd(-row[0], x, to)))


def normalised_plane(p: Four) -> Four:
    """The plane with its normal at unit length; one of no normal has no distance either."""
    length = math.sqrt(dot(p[0], p[0], p[1], p[1], p[2], p[2]))
    if length == 0:
        return p[0], p[1], p[2], 0.0
    share = quotient(1.0, length)
    return p[0] * share, p[1] * share, p[2] * share, p[3] * share


def plane_from_normal(n: Three, p: Three) -> Four:
    """The plane through the point ``p`` that ``n`` is perpendicular to."""
    return normalised_plane((*n, -dot(n[0], p[0], n[1], p[1], n[2], p[2])))


def plane_from_points(one: Three, two: Three, three: Three) -> Four:
    """The plane through three points."""
    a = two[0] - one[0], two[1] - one[1], two[2] - one[2]
    b = three[0] - one[0], three[1] - one[1], three[2] - one[2]
    return plane_from_normal(cross(a, b), one)


def plane_distance(plane: Four, p: Three) -> float:
    """How far the point is from the plane, under nought behind it."""
    return dot(plane[0], p[0], plane[1], p[1], plane[2], p[2]) + plane[3]


def projected(plane: Four, p: Three) -> Three:
    """The point of the plane nearest to ``p``."""
    far = plane_distance(plane, p)
    return (fmuladd(-plane[0], far, p[0]), fmuladd(-plane[1], far, p[1]),
            fmuladd(-plane[2], far, p[2]))  # fmt: skip


def move_plane(t: Affine, plane: Four) -> Four:
    """The plane turned and shifted: its normal turned, and its point nearest the origin moved."""
    n = plane[0], plane[1], plane[2]
    m, _ = separated(t)
    return plane_from_normal(turn(m, n), move(t, (-plane[3] * n[0], -plane[3] * n[1],
                                                 -plane[3] * n[2])))  # fmt: skip
