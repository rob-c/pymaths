"""The Handbook's matrix algorithms against ROOT 6.40.04's ``TMatrixDSymEigen`` and
``TPrincipal``, which are compiled from them: run on arm64, where the machine fuses, the
numbers are the same doubles, the signs of the eigenvectors included."""

from __future__ import annotations

import numpy as np
import pytest

from pymaths.contraction import CONTRACTS, accumulate
from pymaths.linalg import PrincipalComponents, eigen_symmetric, symmetric
from pymaths.linalg.loops import accumulate_in_eights

#: ``TMatrixDSymEigen`` of :func:`matrix`: its eigenvalues, and the first and last eigenvectors.
VALUES = [
    22.817446223571377,
    21.999999999999996,
    10.338217666585429,
    9.1849957993691369,
    6.0840983862495479,
    9.8196190762010302e-16,
    -3.8248638809918565,
    -9.184995799369128,
    -16.597452171843145,
    -22.81744622357138,
]
FIRST = [
    -0.20271486672879896,
    0.6652089984831705,
    -0.24492112778301933,
    -0.36828456280166738,
    0.45091165748615875,
    0.012149523861149307,
    -0.26312202332657247,
    0.082333412472865242,
    0.061986311967077344,
    -0.19354732363036373,
]
LAST = [
    0.5278489061499918,
    -0.30291024670390004,
    0.077878204365516526,
    -0.18474294638719316,
    0.10955826999941108,
    -0.074014988844802135,
    -0.2394219989199225,
    0.20551579980085963,
    0.42244093993840964,
    -0.54215193939837136,
]
#: ``TPrincipal(9, "D")`` of :func:`rows`: each variable's sigma, the eigenvalues, the components
#: of the fourth row, and the row that the first four of those stand for.
PLAIN = [
    (5.3670807293682063, 0.30633063903658181, 11.964462814876057, -0.046122612815090669),
    (4.9553562491061687, 0.25302301344307504, 5.9198669757154185, 10.06736142129556),
    (4.4930501889028571, 0.14273738864896088, 6.1358675704996894, 16.16132247339316),
    (4.0069384267237691, 0.11962150792883258, 3.6120783014470321, 10.927566692115411),
    (4.6097722286464444, 0.093803360703887811, 7.1330845634952169, 9.7258253585644052),
    (4.9074772881118189, 0.064523463506767284, 6.0692010956843045, 13.505006470817227),
    (4.6607104847031877, 0.018329858815273568, 2.2332115521190365, 9.1862627152370795),
    (5.9511903571190414, 0.0016307679166208207, -0.29672956036783638, 18.193709991526987),
    (5.267167697686828, 3.0553789574798395e-17, 3.9968028886505635e-15, 20.507175125193502),
]
#: The same of ``TPrincipal(9, "ND")``.
NORMALISED = [
    (5.3670807293682063, 0.29606085010898192, 2.3637128257217461, -1.278126190992984),
    (4.9553562491061687, 0.23552441022493439, 1.2108841598467597, 10.71524734285696),
    (4.4930501889028571, 0.16786622623167571, 0.95051438752844697, 15.287880657731488),
    (4.0069384267237691, 0.11019519632068016, -1.2807934472458282, 11.666997586899869),
    (4.6097722286464444, 0.095634880517878565, -1.2735983039985546, 9.0797802436882833),
    (4.9074772881118189, 0.073006628931035669, -1.190432972876329, 12.445556948942601),
    (4.6607104847031877, 0.02001462247862805, -0.55249021446712787, 9.0876079771106753),
    (5.9511903571190414, 0.0016971851861854745, 0.058424963585484158, 16.61754899967341),
    (5.267167697686828, 1.1076420405067875e-17, 8.8817841970012523e-16, 20.662503924635686),
]


def same(found, expected, unit: float = 1.0) -> None:
    """The same doubles where the machine fuses as ROOT's did, and elsewhere to 1e-12 of
    ``unit``: the steps are the same, and each is rounded twice there instead of once."""
    if CONTRACTS:
        assert np.asarray(found).tolist() == np.asarray(expected).tolist()
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12 * unit)


def matrix():
    """Ten by ten, symmetric, of small whole numbers."""
    i, j = np.ogrid[:10, :10]
    return (i * 7 + j * 3) % 11 + (j * 7 + i * 3) % 11 - 9.0


def rows():
    """Twelve rows of nine whole numbers."""
    return [[(k * k * (j + 2) + 5 * j) % 17 + float(j) for j in range(9)] for k in range(12)]


def test_the_eigenvalues_and_the_way_the_eigenvectors_point_are_roots() -> None:
    values, vectors = eigen_symmetric(matrix())
    same(values, VALUES, 10.0)
    same(vectors[:, 0], FIRST)
    same(vectors[:, -1], LAST)


def test_the_eigenvectors_are_orthogonal_and_give_the_matrix_back() -> None:
    values, vectors = eigen_symmetric(matrix())
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(10), atol=1e-14)
    np.testing.assert_allclose(vectors @ np.diag(values) @ vectors.T, matrix(), atol=1e-13)


def test_a_diagonal_matrix_is_only_put_in_order() -> None:
    """Nothing to reflect and nothing to turn: rows already beside zeros are left alone."""
    values, vectors = eigen_symmetric(np.diag([3.0, 1.0, 7.0]))
    assert values.tolist() == [7.0, 3.0, 1.0]
    assert vectors.tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]


def test_the_smallest_matrices_have_their_answers_too() -> None:
    assert [each.tolist() for each in eigen_symmetric([[4.0]])] == [[4.0], [[1.0]]]
    assert [each.size for each in eigen_symmetric(np.zeros((0, 0)))] == [0, 0]


def test_a_matrix_with_a_nan_in_it_has_no_numbers_for_an_answer() -> None:
    values, vectors = eigen_symmetric([[1.0, np.nan], [np.nan, 1.0]])
    assert np.isnan(values).all() and np.isnan(vectors).all()


def test_an_iteration_that_does_not_settle_is_an_error(monkeypatch) -> None:
    monkeypatch.setattr(symmetric, "MOST_STEPS", 1)
    with pytest.raises(ArithmeticError, match="did not settle in 1 steps"):
        eigen_symmetric(matrix())


def test_a_sum_done_in_eights_fuses_only_what_is_left_over() -> None:
    x = 1.0 + np.arange(1.0, 20.0) / 2.0**30
    plain = 0.5
    for each in (x[:16] * x[:16]).tolist():
        plain += each
    assert accumulate_in_eights(0.5, x[:16], x[:16]) == plain
    assert accumulate_in_eights(0.5, x, x) == accumulate(plain, x[16:], x[16:])
    assert accumulate_in_eights(0.5, x[:7], x[:7]) == accumulate(0.5, x[:7], x[:7])


@pytest.mark.parametrize(("normalised", "expected"), [(False, PLAIN), (True, NORMALISED)])
def test_the_components_of_rows_added_one_by_one_are_roots(normalised, expected) -> None:
    found = PrincipalComponents(9, normalised)
    for row in rows():
        found.add(np.array(row))
    found.settle()
    components = found.components(rows()[3])
    sigmas, values, theirs, restored = np.array(expected).T
    same(found.sigmas, sigmas, 10.0)
    same(found.values, values)
    same(components, theirs, 100.0)
    same(found.restored(components, 4), restored, 100.0)


def test_many_rows_are_changed_as_each_one_is_and_all_components_give_them_back() -> None:
    found = PrincipalComponents(9)
    data = np.array(rows())
    for row in data:
        found.add(row)
    found.settle()
    components = found.components(data)
    assert components[3].tolist() == found.components(data[3]).tolist()
    np.testing.assert_allclose(found.restored(components, 9), data, atol=1e-12)


def test_cleared_components_begin_again_and_one_row_varies_in_nothing() -> None:
    found = PrincipalComponents(2)
    found.add([1.0, 2.0])
    found.settle()
    assert found.means.tolist() == [1.0, 2.0] and np.isnan(found.values).all()
    found.clear()
    assert (found.rows, found.trace, found.means.tolist()) == (0, 0.0, [0.0, 0.0])
