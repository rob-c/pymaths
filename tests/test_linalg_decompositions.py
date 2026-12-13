"""The inverses, the decompositions and the products of ``pymaths.linalg`` against ROOT
6.40.04's matrix library, which is compiled from the same algorithms: run on arm64, where the
machine fuses, the numbers are the same doubles."""

from __future__ import annotations

import numpy as np
import pytest

from pymaths.contraction import CONTRACTS
from pymaths.linalg import (
    Singular,
    Unsettled,
    decompose_cholesky,
    decompose_lu,
    decompose_lu_by_size,
    decompose_svd,
    diagonal_product,
    invert_cholesky,
    invert_cramer,
    invert_lu,
    multiply,
    solve_cholesky,
    solve_lu,
    svd,
)

TOLERANCE = 2.0**-52
#: ``InvertFast`` of :func:`matrix`: the determinant, and the inverse's first corner.
CRAMER = {
    2: (
        -25,
        [
            [-0.28000000000000003, -0.040000000000000001],
            [0.12, 0.16],
        ],
    ),
    3: (
        -187,
        [
            [-0.33689839572192509, -0.090909090909090898],
            [0.14438502673796791, 0.1818181818181818],
        ],
    ),
    4: (
        -4105,
        [
            [-0.12862362971985383, -0.036297198538367846],
            [0.00097442143727162001, 0.14421437271619977],
        ],
    ),
    6: (
        -107987,
        [
            [-0.13058979321585004, -0.030049913415503716],
            [0.042986655801161247, 0.12547806680433754],
        ],
    ),
}
#: ``Invert`` of the ten by ten one: the same.
DETERMINANT = 1488755444.0000005
INVERSE = [
    [-0.11116793202470397, -0.029699854451044408],
    [0.022973132449549592, 0.1232642303607254],
]
#: ``TDecompLU`` of it, solved for ``0, 0, 2, 3 ... 9``: a vector, and a column of a matrix.
OF_A_VECTOR = [
    -0.23641870894142661,
    -0.95255890798945786,
    -3.0079855237795505,
    -0.236418708941426,
    0.7267613390503912,
    0.67172809881593987,
    2.7271547146060331,
    -0.044412100232091592,
    0.58081900790684904,
    0.72676133905039131,
]
OF_A_COLUMN = [
    -0.23641870894142658,
    -0.95255890798945786,
    -3.0079855237795505,
    -0.23641870894142605,
    0.7267613390503912,
    0.67172809881593987,
    2.7271547146060331,
    -0.044412100232091564,
    0.58081900790684915,
    0.72676133905039131,
]
#: ``TDecompSVD`` of :func:`thirds`: the singular values, and the corners of ``U`` and ``V``.
SINGULAR = [
    10.348356665925035,
    6.4946795232147032,
    6.287846204932281,
    4.1701450975775431,
    3.6300053058210948,
    3.0455332577013294,
    2.5659660533661248,
    2.1554177958884284,
    1.8203777994051997,
    1.2590931709391762,
]
LEFT = [
    [0.1271459912847476, 0.065530664465629329],
    [0.37799793552515099, -0.29776788953580785],
]
RIGHT = [
    [0.12314371448163262, -0.371503238247196],
    [0.29031075530194611, 0.17929139789943699],
]
#: ``A A^T`` and ``A^T A`` of it, corners, and ``A x`` with ``x`` a third, a quarter and so on.
BY_TRANSPOSE = [
    [11.666666666666666, -1.5555555555555554, 4.2222222222222223],
    [-1.5555555555555554, 26.111111111111111, 6.6666666666666661],
    [4.2222222222222223, 6.6666666666666661, 26.777777777777775],
]
TRANSPOSE_BY = [
    [15.222222222222221, 3.333333333333333, -2.5555555555555554],
    [3.333333333333333, 22.999999999999996, 7.333333333333333],
    [-2.5555555555555554, 7.333333333333333, 20.111111111111111],
]
BY_VECTOR = [
    0.018759018759018743,
    1.7567099567099564,
    1.5969817219817219,
    1.6619167869167868,
    1.8297017797017796,
    0.10978835978835975,
    1.5755170755170758,
    1.5250481000481,
    1.1418350168350169,
    1.5235088985088985,
    0.7711880711880712,
    0.89829244829244814,
]
#: ``TDecompChol`` of ``A^T A + 1`` of it: ``U`` and the inverse at four places, and the
#: solution for ``-3, -2 ... 6``.
UPPER = [[4.0276819911981905, -0.55173725906824522], [2.4489859877542797, -0.64468935889058643]]
SOLVED = [
    -0.33952745652898564,
    -1.337499935605591,
    -1.0127032333823631,
    -0.2714738878257123,
    -0.12798276404654826,
    0.67166443247879482,
    0.41507354047120537,
    0.1911760502742316,
    1.3533068660755843,
    0.70601125274863485,
]
INVERTED = [[0.1048535927915028, 0.015533313647307671], [0.17353684860894431, 0.025837317565322582]]


def same(found, expected, unit: float = 1.0) -> None:
    """The same doubles where the machine fuses as ROOT's did, and elsewhere to 1e-12 of
    ``unit``: the steps are the same, and each is rounded twice there instead of once."""
    if CONTRACTS:
        assert np.asarray(found).tolist() == np.asarray(expected).tolist()
    np.testing.assert_allclose(found, expected, rtol=1e-12, atol=1e-12 * unit)


def matrix(rows: int, columns: int | None = None):
    """Small whole numbers, in no order to speak of."""
    i, j = np.ogrid[:rows, : columns or rows]
    return (i * 7 + j * 3) % 11 + (i * j) % 5 - 4.0


def thirds():
    """Twelve by ten, and no element a whole number."""
    return matrix(12, 10) / 3.0


@pytest.mark.parametrize("size", CRAMER)
def test_a_small_inverse_by_cramers_rule_is_roots(size: int) -> None:
    inverse, det = invert_cramer(matrix(size))
    expected, corner = CRAMER[size]
    same(det, expected)
    same(inverse[:2, :2], corner)


@pytest.mark.parametrize("first", [(3, 1, 2), (1, 3, 2), (1, 2, 3)])
def test_three_rows_are_inverted_whichever_of_them_is_the_largest(first) -> None:
    """Each gives the determinant from other cofactors."""
    m = np.array([[first[0], 1, 0], [first[1], 0, 1], [first[2], 5, 2]], dtype=float)
    inverse, det = invert_cramer(m)
    np.testing.assert_allclose(inverse @ m, np.eye(3), atol=1e-14)
    assert det == pytest.approx(np.linalg.det(m))


@pytest.mark.parametrize(("size", "det"), [(2, 0.0), (3, None), (5, 0.0)])
def test_a_small_matrix_with_no_inverse_has_none(size: int, det: float | None) -> None:
    assert invert_cramer(np.ones((size, size))) == (None, det)


def test_the_inverse_and_the_determinant_by_crouts_method_are_roots() -> None:
    factors = decompose_lu(matrix(10), TOLERANCE)
    mantissa, exponent = diagonal_product(np.diag(factors.lu), TOLERANCE)
    same(mantissa * factors.sign * 2.0**exponent, DETERMINANT)
    same(invert_lu(factors)[:2, :2], INVERSE)
    assert factors.zeros == 0


def test_a_vector_and_a_column_are_solved_for_each_as_root_solves_it() -> None:
    """The two sums differ in the last digit: a vector's elements are next to one another."""
    factors = decompose_lu(matrix(10), TOLERANCE)
    right = np.array([0.0, 0.0, *range(2, 10)])
    same(solve_lu(factors, right), OF_A_VECTOR)
    same(solve_lu(factors, np.stack([right, np.ones(10)], axis=1))[:, 0], OF_A_COLUMN)
    assert solve_lu(factors, np.zeros(10)).tolist() == [0.0] * 10


def test_a_pivot_of_nought_is_singular_and_a_small_one_is_counted() -> None:
    with pytest.raises(Singular, match="matrix is singular"):
        decompose_lu(np.ones((3, 3)), TOLERANCE)
    with pytest.raises(Singular, match="matrix is singular"):
        decompose_lu(np.zeros((2, 2)), TOLERANCE)
    assert decompose_lu([[1.0, 0.0], [0.0, 1e-17]], TOLERANCE).zeros == 1


@pytest.mark.parametrize(
    ("diagonal", "expected"),
    [
        ([1024.0], (0.25, 12.0)),
        ([2.0, 3.0, 4.0], (0.09375, 8.0)),
        ([1e-200, 1e-200], (6.6105596879024855e-278, -408.0)),
        ([1e200, 1e200], (1.5127312167380149e277, 408.0)),
        ([2.0, 1e-300, 3.0], (0.0, 0.0)),
    ],
)
def test_a_determinant_is_kept_as_a_mantissa_and_a_power_of_two(diagonal, expected) -> None:
    """ROOT's ``TDecompBase::DiagProd``, which is out of steps after a hundred either way."""
    tolerance = 1e-250
    assert diagonal_product(diagonal, tolerance) == pytest.approx(expected, rel=1e-12)


def test_the_singular_values_and_vectors_are_roots() -> None:
    left, sizes, right = decompose_svd(thirds())
    same(sizes, SINGULAR, 10.0)
    same(left[:2, :2], LEFT)
    same(right[:2, :2], RIGHT)
    assert left.shape == (12, 12)
    np.testing.assert_allclose((left[:, :10] * sizes) @ right.T, thirds(), atol=1e-13)


@pytest.mark.parametrize(
    "given",
    [
        [[3.0], [4.0]],
        [[-5.0]],
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]],
        [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 3.0]],
        np.diag([2.0, 1.0], 1),
        np.ones((4, 4)),
    ],
)
def test_matrices_short_of_rank_are_decomposed_too(given) -> None:
    """One column, one element, and noughts on the diagonal that have to be rotated away."""
    given = np.array(given)
    left, sizes, right = decompose_svd(given)
    count = len(sizes)
    np.testing.assert_allclose((left[:, :count] * sizes) @ right.T, given, atol=1e-14)
    np.testing.assert_allclose(left.T @ left, np.eye(len(given)), atol=1e-14)
    np.testing.assert_allclose(sizes, np.linalg.svd(given, compute_uv=False), atol=1e-14)


def test_sweeps_that_do_not_settle_are_an_error(monkeypatch) -> None:
    monkeypatch.setattr(svd, "_SWEEPS", 0)
    with pytest.raises(Unsettled, match="no convergence after 1 steps"):
        decompose_svd(thirds())
    monkeypatch.undo()
    with pytest.raises(Unsettled, match="no convergence after 21 steps"):
        decompose_svd(np.zeros((2, 2)))  # nothing is small beside nought: ROOT fails too


def test_products_are_added_in_roots_order() -> None:
    """A row by a row, as of a transpose or a vector, is not added as a row by a column is."""
    m = thirds()
    same(multiply(m, m.T, adjacent=True)[:3, :3], BY_TRANSPOSE)
    same(multiply(m.T, m)[:3, :3], TRANSPOSE_BY)
    same(multiply(m, [1.0 / (i + 3) for i in range(10)]), BY_VECTOR)


def test_choleskys_decomposition_is_roots() -> None:
    square = multiply(thirds().T, thirds()) + np.eye(10)
    upper = decompose_cholesky(square)
    for found, expected in ((upper, UPPER), (invert_cholesky(upper), INVERTED)):
        same([found[0, [0, 9]], found[8, [8, 9]]], expected)
    same(solve_cholesky(upper, np.arange(-3.0, 7.0)), SOLVED)


@pytest.mark.parametrize("last", [4.0, 3.0, float("nan")])
def test_a_matrix_not_positive_definite_has_no_cholesky_decomposition(last: float) -> None:
    with pytest.raises(Singular, match="not positive definite"):
        decompose_cholesky([[1.0, 2.0], [2.0, last]])


def test_gauss_takes_the_largest_of_a_column_for_its_pivot() -> None:
    """Crout's takes the first row's, which is half of the largest there."""
    values = [[1.0, 2.0, 0.5], [4.0, 400.0, 1.0], [2.0, 1.0, 8.0]]
    factors = decompose_lu_by_size(values, TOLERANCE)
    assert factors.swaps[0] == 1
    assert decompose_lu(values, TOLERANCE).swaps[0] == 0
    right = np.array([1.0, 2.0, 3.0])
    assert values @ solve_lu(factors, right) == pytest.approx(right)
    assert factors.sign * np.prod(factors.lu.diagonal()) == pytest.approx(np.linalg.det(values))


def test_gauss_stops_at_a_column_of_noughts_but_not_at_the_last() -> None:
    with pytest.raises(Singular):
        decompose_lu_by_size(np.zeros((2, 2)), TOLERANCE)
    assert decompose_lu_by_size([[1.0, 1.0], [1.0, 1.0]], TOLERANCE).lu[1, 1] == 0.0


def test_a_product_may_have_nothing_to_add() -> None:
    assert multiply(np.zeros((3, 0)), np.zeros(0)).tolist() == [0.0, 0.0, 0.0]
    assert multiply(np.zeros((0, 3)), np.zeros(3)).shape == (0,)
