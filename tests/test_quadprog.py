"""Quadratic programmes against ROOT 6.40.04's solvers, which are OOQP's: the same steps, so on
a machine that fuses its multiply-adds the same doubles, and elsewhere the same solution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pymaths.contraction import CONTRACTS
from pymaths.quadprog import (
    Bounds,
    Gondzio,
    InteriorPoint,
    Mehrotra,
    Point,
    Problem,
    Progress,
    Residual,
    Status,
    solve,
)

#: What ROOT calls the slacks and the prices of each kind of bound.
NAMES = {
    ("s", "low"): ("t", "lambda"), ("s", "high"): ("u", "pi"),
    ("x", "low"): ("v", "gamma"), ("x", "high"): ("w", "phi"),
}  # fmt: skip


def recorded() -> list[dict[str, Any]]:
    """Each programme ROOT was given, as ``begin`` describes it, and what it answered."""
    cases: list[dict[str, Any]] = []
    path = Path(__file__).parent / "data" / "quadratic-programmes-6.40.txt"
    for line in path.read_text().splitlines():
        name, *values = line.split()
        if name == "begin":
            cases.append({"name": values[0], "asked": [float(value) for value in values[1:]]})
        else:
            cases[-1][name] = np.array(values, dtype=np.float64)
    return cases


class Numbers:
    """The multiples of a sixty-fourth that the recorded programmes are made of."""

    def __init__(self) -> None:
        self.seed = 12345

    def __call__(self, *shape: int) -> Any:
        values = []
        for _ in range(int(np.prod(shape))):
            self.seed = self.seed * 16807 % 2147483647
            values.append((self.seed % 200 - 100) / 64)
        return np.array(values).reshape(shape)


def programme(n: int, equations: int, rows: int, kind: int, impossible: float) -> Problem:
    numbers = Numbers()
    first = numbers(n, n + 1)
    root = first[:, 1:]
    both = numbers(equations, n + 1)
    row, at = np.arange(rows), np.arange(n)
    low = ((kind == 1) | ((kind == 2) & (at % 2 == 1))).astype(float)
    high = ((kind == 2) & (at % 3 == 0)).astype(float)
    row_low, row_high = (row % 3 != 1).astype(float), (row % 3 != 0).astype(float)
    return Problem(
        first[:, 0], np.eye(n) + root.T @ root,
        Bounds(low * (-0.125 if kind == 2 else 0.0), low, high * 0.25, high),
        (both[:, :-1], both[:, -1] + impossible),
        (numbers(rows, n), Bounds(row_low * -0.25, row_low, row_high * 0.5, row_high)),
    )  # fmt: skip


def named(at: Point) -> dict[str, Any]:
    """What ``at`` holds, by ROOT's names."""
    held = {name: getattr(at, name) for name in "xyzs"}
    for pair in at.pairs:
        slack, price = NAMES[pair.of, pair.side]
        held[slack], held[price] = pair.slack, pair.price
    return held


@pytest.mark.parametrize("case", recorded(), ids=lambda case: f"{case['name']}-{case['asked'][4]}")
def test_every_number_of_a_solution_is_roots(case: dict[str, Any]) -> None:
    n, equations, rows, kind, gondzio, impossible = case["asked"]
    problem = programme(int(n), int(equations), int(rows), int(kind), impossible)
    search = (Gondzio if gondzio else Mehrotra)()
    at = Point(problem)
    left = Residual(at)
    status = search.solve(problem, at, left)
    assert status == case["end"][0]
    if impossible and not CONTRACTS:
        return  # a search that gets nowhere gets there by its rounding errors
    got = named(at)
    got["end"] = [status, problem.objective(at.x), left.gap, left.size, at.gap(), search.scale]
    for name, values in got.items():
        if CONTRACTS:
            assert np.array_equal(values, case[name]), name
        else:  # the same steps, each rounded twice where arm64 rounds once
            assert values == pytest.approx(case[name], rel=1e-8, abs=1e-8), name


def test_the_shares_of_a_portfolio_go_as_the_inverse_of_their_variances() -> None:
    share = Problem(np.zeros(2), np.diag([1.0, 3.0]), Bounds.above(np.zeros(2)),
                    equal=(np.ones((1, 2)), np.ones(1)))  # fmt: skip
    assert solve(share).x == pytest.approx([0.75, 0.25])
    assert solve(share, Mehrotra).x == pytest.approx([0.75, 0.25])


def test_a_programme_that_cannot_be_solved_says_why() -> None:
    impossible = Problem(
        np.ones(2), np.eye(2), Bounds.above(np.zeros(2)), (np.ones((1, 2)), np.array([-1.0]))
    )
    with pytest.raises(ValueError, match="no solution was found: "):
        solve(impossible)


def test_a_search_is_given_up_after_so_many_iterations() -> None:
    class Hasty(Mehrotra):
        most = 2

    with pytest.raises(ValueError, match="too many"):
        solve(Problem(np.ones(2), np.eye(2), Bounds.above(np.zeros(2))), Hasty)


def test_a_search_tells_whoever_watches_how_it_stands() -> None:
    told: list[Progress] = []
    problem = Problem(np.ones(2), np.eye(2), Bounds.above(np.zeros(2)))
    at = Point(problem)
    search = Gondzio(told.append)
    assert search.solve(problem, at, Residual(at)) is Status.SOLVED
    assert [progress.stage for progress in told[:4]] == [0, 2, 0, 2]
    assert told[-1].stage == 1
    assert told[-1].status is Status.SOLVED
    assert told[-1].iteration == search.iterations


def test_a_search_that_gets_no_nearer_or_whose_slacks_vanish_is_given_up() -> None:
    problem = Problem(np.ones(2), np.eye(2), Bounds.above(np.zeros(2)))
    left = Residual(Point(problem))
    left.size = 1.0
    stuck = InteriorPoint()
    stuck.scale = 1.0
    ended = [stuck._status(left, 1.0) for _ in range(31)]
    assert set(ended[:30]) == {Status.NOT_FINISHED}
    assert ended[30] is Status.UNKNOWN
    lopsided = InteriorPoint()
    lopsided.scale = 1.0
    assert lopsided._status(left, 1.0) is Status.NOT_FINISHED
    assert lopsided._status(left, 1.0e-9) is Status.UNKNOWN


def test_a_system_with_no_solution_gives_back_what_was_asked_of_it() -> None:
    """The equation is there twice, so either one's price may be anything."""
    twice = Problem(np.ones(3), np.zeros((3, 3)), Bounds.none(3), (np.ones((2, 3)), np.ones(2)))
    at = Point(twice)
    assert Mehrotra().solve(twice, at, Residual(at)) is not Status.SOLVED


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        ((np.zeros(2), np.zeros(3), np.zeros(2), np.zeros(2)), "of one length"),
        ((np.zeros(2), np.zeros(2), np.zeros(3), np.zeros(3)), "of one length"),
        ((np.ones(2), np.zeros(2), np.zeros(2), np.zeros(2)), "must be given as nought"),
    ],
)
def test_bounds_that_contradict_themselves_are_refused(bounds: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Bounds(*bounds)


def test_matrices_that_do_not_fit_the_unknowns_are_refused() -> None:
    with pytest.raises(ValueError, match="a programme in 2 unknowns"):
        Problem(np.zeros(2), np.zeros((3, 3)), Bounds.none(2))


def test_a_row_with_no_bound_is_refused() -> None:
    free = Problem(np.ones(2), np.eye(2), Bounds.none(2),
                   between=(np.ones((1, 2)), Bounds.none(1)))  # fmt: skip
    with pytest.raises(ValueError, match="constrains nothing"):
        solve(free)
