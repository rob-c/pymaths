"""Rotations as their nine numbers: multiplied, put right, and turning a vector.

An axis is named by its place, 0 for x, 1 for y and 2 for z; a turn about one is the cosine
and the sine of its angle.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from ..contraction import fmuladd
from .arithmetic import Matrix, Three, dot, quotient

__all__ = [
    "IDENTITY", "axial_matrix", "axial_product", "multiply_axial", "multiply_matrices",
    "rectify_matrix", "turn", "turn_axial",
]  # fmt: skip

#: The rotation that leaves everything where it is.
IDENTITY: Matrix = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def turn(m: Matrix, v: Three) -> Three:
    """The vector ``v`` turned by the matrix."""
    x, y, z = v
    return (dot(m[0], x, m[1], y, m[2], z), dot(m[3], x, m[4], y, m[5], z),
            dot(m[6], x, m[7], y, m[8], z))  # fmt: skip


def turn_axial(axis: int, c: float, s: float, v: Three) -> Three:
    """The vector turned about one axis, whose own component is kept."""
    x, y, z = v
    if axis == 0:
        return x, dot(c, y, -s, z), dot(c, z, s, y)
    if axis == 1:
        return dot(c, x, s, z), y, dot(c, z, -s, x)
    return dot(c, x, -s, y), dot(c, y, s, x), z


def multiply_matrices(a: Matrix, b: Matrix) -> Matrix:
    """``a b``: the turn ``b`` and then the turn ``a``."""
    first, second, third = (turn(a, (b[at], b[at + 3], b[at + 6])) for at in range(3))
    return (first[0], second[0], third[0], first[1], second[1], third[1],
            first[2], second[2], third[2])  # fmt: skip


def multiply_axial(m: Matrix, axis: int, c: float, s: float) -> Matrix:
    """The matrix times a turn about one axis, which mixes the other two of its columns."""
    one, two, three = ((m[at], m[at + 1], m[at + 2]) for at in (0, 3, 6))
    return (*_row_axial(one, axis, c, s), *_row_axial(two, axis, c, s),
            *_row_axial(three, axis, c, s))  # fmt: skip


def _row_axial(row: Three, axis: int, c: float, s: float) -> Three:
    x, y, z = row
    if axis == 0:
        return x, dot(y, c, z, s), dot(z, c, -y, s)
    if axis == 1:
        return dot(x, c, -z, s), y, dot(x, s, z, c)
    return dot(x, c, y, s), dot(y, c, -x, s), z


def axial_matrix(axis: int, c: float, s: float) -> Matrix:
    """The matrix of a turn about one axis."""
    if axis == 0:
        return 1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c
    if axis == 1:
        return c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c
    return c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0


#: The products of turns about two different axes, the first's cosine and sine and then the
#: second's: every element is one product, or one of the four itself.
AXIAL_PRODUCTS: dict[tuple[int, int], Callable[[float, float, float, float], Matrix]] = {
    (0, 1): lambda c, s, d, t: (d, 0.0, t, s * t, c, -s * d, -t * c, s, c * d),
    (0, 2): lambda c, s, d, t: (d, -t, 0.0, c * t, c * d, -s, s * t, d * s, c),
    (1, 0): lambda c, s, d, t: (c, t * s, s * d, 0.0, d, -t, -s, c * t, d * c),
    (1, 2): lambda c, s, d, t: (c * d, -c * t, s, t, d, 0.0, -d * s, s * t, c),
    (2, 0): lambda c, s, d, t: (c, -d * s, t * s, s, d * c, -c * t, 0.0, t, d),
    (2, 1): lambda c, s, d, t: (d * c, -s, c * t, d * s, c, t * s, -t, 0.0, d),
}


def axial_product(first: int, c: float, s: float, second: int, d: float, t: float) -> Matrix:
    """The matrix of a turn about the axis ``second`` and then one about the axis ``first``."""
    return AXIAL_PRODUCTS[first, second](c, s, d, t)


def rectify_matrix(m: Matrix) -> Matrix:
    """The rotation nearest to ``m``: ``m`` times one over the square root of ``m^T m``, found
    from Cholesky's triangle of it."""
    inverse = _inverse_root(_squares(m))
    one, two, three = ((m[at], m[at + 1], m[at + 2]) for at in (0, 3, 6))
    return (*turn(inverse, one), *turn(inverse, two), *turn(inverse, three))


def _squares(m: Matrix) -> tuple[float, ...]:
    """``m^T m``, the six numbers of it on and over its diagonal."""
    return tuple(dot(m[i], m[j], m[i + 3], m[j + 3], m[i + 6], m[j + 6])
                 for i in range(3) for j in range(i, 3))  # fmt: skip


def _inverse_root(squares: tuple[float, ...]) -> Matrix:
    """``V V^T``, with ``V`` the inverse of the triangle the matrix of ``squares`` is made by."""
    m11, m12, m13, m22, m23, m33 = squares
    u11 = _root(m11)
    u21, u31 = quotient(m12, u11), quotient(m13, u11)
    u22 = _root(fmuladd(-u21, u21, m22))
    u32 = quotient(m23 - quotient(m12 * m13, m11), u22)
    v33 = quotient(1.0, _root(fmuladd(-u32, u32, fmuladd(-u31, u31, m33))))
    v32 = quotient(-v33 * u32, u22)
    v31 = quotient(-dot(v32, u21, v33, u31), u11)
    v22 = quotient(1.0, u22)
    return _gram((quotient(1.0, u11), quotient(-v22 * u21, u11), v31), (v22, v32), v33)


def _gram(first: Three, second: tuple[float, float], v33: float) -> Matrix:
    """The products of the columns of a triangle with one another."""
    v11, v21, v31 = first
    v22, v32 = second
    n11 = dot(v11, v11, v21, v21, v31, v31)
    n12 = dot(v11, v21, v21, v22, v31, v32)
    n13 = dot(v11, v31, v21, v32, v31, v33)
    n22 = dot(v21, v21, v22, v22, v32, v32)
    n23 = dot(v21, v31, v22, v32, v32, v33)
    n33 = dot(v31, v31, v32, v32, v33, v33)
    return n11, n12, n13, n12, n22, n23, n13, n23, n33


def _root(value: float) -> float:
    """The square root as C takes it: of a negative number it is not a number."""
    return math.sqrt(value) if value >= 0 else math.nan
