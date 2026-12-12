"""GSL's other integrators: every number below is what GSL 2.7 answers, through ROOT 6.40.04's
``GSLIntegrator`` and ``GSLMCIntegrator`` on arm64."""

from __future__ import annotations

import math

import pytest

from pymaths.quad import (
    EMAXITER,
    EROUND,
    ESING,
    ETOL,
    Miser,
    Uniforms,
    Vegas,
    monte_carlo,
    qag,
    qagi,
    qagil,
    qagiu,
    qng,
)
from pymaths.quad.montecarlo import _Side

#: GSL's C is compiled with fused multiply-adds on arm64 and without them elsewhere, so a sum
#: of some hundred products agrees to a few units in the last place and an error estimate,
#: which is the difference of two such sums, to fewer digits.
SUM_REL, ERROR_REL = 1e-13, 5e-3


def peak(x: float) -> float:
    return 1 / (1 + 25 * x * x)


def gaussian(x: float) -> float:
    return math.exp(-x * x)


def singular(x: float) -> float:
    return math.log(x) / math.sqrt(x)


@pytest.mark.parametrize(
    ("key", "error", "evaluations"),
    [
        (1, 2.7388819049828205e-14, 180),
        (2, 7.5259949440244896e-15, 147),
        (3, 6.313023376763394e-15, 124),
        (4, 6.3174496336370008e-15, 164),
        (5, 1.5599810660021896e-14, 153),
        (6, 6.3161407789553675e-15, 183),
    ],
)
def test_each_rule_of_the_adaptive_integrator_divides_as_gsl_divides(
    key: int, error: float, evaluations: int
) -> None:
    points = (15, 21, 31, 41, 51, 61)[key - 1]
    found = qag(peak, -1.0, 2.0, 0.0, 1e-12, 1000, key)
    assert found.value == pytest.approx(0.56890568824975007, rel=SUM_REL)
    assert found.error == pytest.approx(error, rel=ERROR_REL)
    assert (found.status, found.intervals * points) == (0, evaluations)


def test_an_adaptive_integral_that_runs_out_of_intervals_says_so() -> None:
    found = qag(singular, 0.0, 1.0, 0.0, 1e-12, 10, 1)
    assert found.value == pytest.approx(-3.9665328765120127, rel=SUM_REL)
    assert found.error == pytest.approx(0.43755713747160385, rel=ERROR_REL)
    assert found.status == EMAXITER
    assert qag(singular, 0.0, 1.0, 0.0, 1e-12, 1000, 1).status == 0


def test_a_rule_that_answers_at_once_divides_nothing() -> None:
    assert qag(math.exp, 0.0, 1.0, 1e-9, 1e-9) == (pytest.approx(math.e - 1), *[
        pytest.approx(0.0, abs=1e-13), 0, 1])  # fmt: skip


def test_the_adaptive_integrator_says_what_stopped_it() -> None:
    """A kink asked for more digits than there are is roundoff; a pole cannot be halved away."""
    kink = qag(lambda x: math.sqrt(abs(x - 0.3)), -1.0, 2.0, 0.0, 1.2e-14, 1000, 1)
    pole = qag(lambda x: 1 / abs(x - 1 / 3) if x != 1 / 3 else 0.0, 0.0, 1.0, 0.0, 1e-9, 5000, 1)
    assert kink.value == pytest.approx(2.4658379135985204, rel=SUM_REL)
    assert (kink.status, kink.intervals * 15) == (EROUND, 885)
    assert pole.status == ESING


def test_an_impossible_tolerance_is_refused_by_both_rules() -> None:
    with pytest.raises(ValueError, match="cannot achieve that tolerance"):
        qag(peak, 0.0, 1.0, 0.0, 1e-16)
    with pytest.raises(ValueError, match="cannot achieve that tolerance"):
        qng(peak, 0.0, 1.0, 0.0, 1e-16)


@pytest.mark.parametrize(
    ("half", "value", "error", "status", "points"),
    [
        (0.5, 0.47611597987301257, 5.2859503292808655e-15, 0, 87),
        (5.0, 0.61383727806238964, 1.3599947022940262, ETOL, 87),
        (0.2, 0.31415926535897931, 3.4878684980086436e-15, 0, 43),
    ],
)
def test_the_fixed_rule_takes_the_next_longer_formula_only_when_it_must(
    half: float, value: float, error: float, status: int, points: int
) -> None:
    found = qng(peak, -half, half, 1e-9, 1e-9)
    assert found[:2] == (pytest.approx(value, rel=SUM_REL), pytest.approx(error, rel=ERROR_REL))
    assert found[2:] == (status, points)


def test_the_fixed_rule_is_done_in_21_points_for_an_exponential() -> None:
    assert qng(math.exp, 0.0, 1.0, 1e-9, 1e-9) == (
        pytest.approx(1.7182818284590453, rel=SUM_REL), pytest.approx(1.9076760487502457e-14),
        0, 21)  # fmt: skip


def test_an_infinite_range_is_folded_onto_the_unit_interval() -> None:
    whole, low, up = (
        qagi(gaussian, 1e-9, 1e-9),
        qagil(gaussian, 0.5, 1e-9, 1e-9),
        qagiu(gaussian, 0.5, 1e-9, 1e-9),
    )
    assert (whole[0], low[0], up[0]) == (
        pytest.approx(1.7724538509055159, rel=SUM_REL),
        pytest.approx(1.3475079318655505, rel=SUM_REL),
        pytest.approx(0.42494591903996554, rel=SUM_REL),
    )
    assert (whole[1], low[1], up[1]) == (
        pytest.approx(6.931910846693866e-10, rel=ERROR_REL),
        pytest.approx(1.685558506280861e-12, rel=ERROR_REL),
        pytest.approx(1.6995651541450764e-11, rel=ERROR_REL),
    )


def plane(x: list[float]) -> float:
    return x[0] + x[1]


def wedge(x: list[float]) -> float:
    return math.exp(-x[0] * x[0] - 2 * x[1]) * x[2]


UNIT, WEDGE = ([0.0, 0.0], [1.0, 1.0]), ([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])


def test_plain_monte_carlo_draws_gsl_s_points() -> None:
    assert monte_carlo(plane, *UNIT, 100000, Uniforms()) == (
        pytest.approx(0.99973776220155697, rel=SUM_REL),
        pytest.approx(0.0012891707846694562, rel=1e-9),
    )
    assert monte_carlo(plane, *UNIT, 1, Uniforms())[1] == math.inf


def test_miser_spends_its_points_where_gsl_spends_them() -> None:
    assert Miser().integrate(plane, *UNIT, 100000, Uniforms()) == (
        pytest.approx(0.99988065456432196, rel=SUM_REL),
        pytest.approx(0.00026590927090581421, rel=1e-9),
    )
    assert Miser().integrate(wedge, *WEDGE, 20000, Uniforms()) == (
        pytest.approx(1.6485222722400663, rel=SUM_REL),
        pytest.approx(0.005745230383333729, rel=1e-9),
    )


def test_miser_weighs_a_flat_half_like_the_other_and_dithers_its_cut() -> None:
    """A constant has no variance on either side, so the halves share the calls equally."""
    flat = Miser(dither=0.1).integrate(lambda x: 2.0, *UNIT, 5000, Uniforms())
    assert flat == (pytest.approx(2.0), pytest.approx(0.0, abs=1e-9))


def test_miser_refuses_what_it_cannot_sample() -> None:
    with pytest.raises(ValueError, match="alpha must not be negative"):
        Miser(alpha=-1.0).integrate(plane, *UNIT, 1000, Uniforms())
    with pytest.raises(ValueError, match="too few calls"):
        Miser(min_calls=1, min_calls_per_bisection=2).integrate(plane, *UNIT, 10, Uniforms())
    with pytest.raises(ValueError, match="no points in one half"):
        Miser()._best([(_Side().sigma(1.0), 1.0)], Uniforms())


def test_miser_takes_an_axis_at_random_when_no_spread_can_be_compared() -> None:
    axis, left, right = Miser()._best([(math.nan, math.nan)] * 3, Uniforms())
    assert (axis in range(3), left, right) == (True, 1.0, 1.0)


def test_vegas_samples_by_strata_by_importance_and_by_importance_alone() -> None:
    chosen, alone = Vegas(), Vegas(mode=0)
    assert Vegas().integrate(plane, *UNIT, 100000, Uniforms()) == (
        pytest.approx(0.99999776657277617, rel=SUM_REL),
        pytest.approx(3.2272180807873287e-06, rel=1e-9),
    )
    assert chosen.integrate(wedge, *WEDGE, 20000, Uniforms())[0] == pytest.approx(
        1.6494430436623915, rel=SUM_REL
    )
    assert alone.integrate(wedge, *WEDGE, 20000, Uniforms())[0] == pytest.approx(
        1.6500027954958671, rel=SUM_REL
    )
    assert (chosen.chisq, alone.chisq) == (
        pytest.approx(1.1884681137618913, rel=1e-9),
        pytest.approx(0.52110898907629288, rel=1e-9),
    )


def test_vegas_goes_on_at_the_stage_it_is_told_to() -> None:
    """Stage 1 keeps the grid, 2 the average as well, and 3 the bins and boxes with them."""
    grid, rng = Vegas(), Uniforms()
    found = []
    for stage in range(4):
        grid.stage = stage
        found.append((*grid.integrate(wedge, *WEDGE, 2000, rng), grid.chisq))
        assert grid.stage == 1
    expected = [
        (1.649605556809707, 0.0022318410624616964, 0.5536315968097244),
        (1.6542851157398362, 0.0019542554350777588, 0.96013684749904382),
        (1.6534020967636183, 0.0014282397936152401, 0.58347587197480832),
        (1.6521247922750284, 0.0012371557710646828, 1.251449446050189),
    ]
    assert found == [pytest.approx(each, rel=1e-9) for each in expected]


def test_vegas_has_no_weight_to_give_an_integrand_that_is_zero_everywhere() -> None:
    assert Vegas().integrate(lambda x: 0.0, *UNIT, 100, Uniforms()) == (0.0, 0.0)


def test_an_iteration_with_no_variance_is_weighed_as_the_ones_before_it_were() -> None:
    grid = Vegas()
    grid._sums, grid._samples = [4.0, 8.0], 2
    assert grid._averaged(2.0, 0.0, (2.0, 0.5), 2) == (2.0, pytest.approx(math.sqrt(1 / 6)))


def test_a_box_with_an_end_below_its_start_is_refused() -> None:
    with pytest.raises(ValueError, match="greater than its lower one"):
        monte_carlo(plane, [0.0, 1.0], [1.0, 1.0], 10, Uniforms())


def test_the_uniforms_are_gsl_s_and_a_zero_is_passed_over() -> None:
    """``gsl_rng_mt19937`` at seed 4357 starts at 4293858116; zero is drawn again."""
    first = Uniforms()
    assert first.uniform() * 4294967296.0 == 4293858116
    drawn = Uniforms()
    drawn._drawn = iter([0, 2147483648, 0xFFFFFFFF, 10])
    assert drawn.uniform_pos() == 0.5
    assert drawn.uniform_int(4) == 0


def test_vegas_keeps_the_last_iterations_own_error_beside_the_averages() -> None:
    """ROOT's ``Sigma()``, for two calls that go on from one another, to its printed digits."""
    grid, rng = Vegas(), Uniforms()
    found = []
    for _ in range(2):
        value, error = grid.integrate(
            lambda x: math.exp(x[0] * x[1]), [0.0, 0.0], [1.0, 2.0], 5000, rng
        )
        found.append((value, error, grid.sigma))
    assert found[0] == pytest.approx(
        (3.6839908348568189, 0.00026463638636868266, 0.00056373797205125451), rel=1e-11
    )
    assert found[1] == pytest.approx(
        (3.6837515022056313, 0.00025319071521767532, 0.00056503249138178035), rel=1e-11
    )


def test_vegas_has_no_error_to_keep_of_a_function_that_is_nothing() -> None:
    grid = Vegas()
    assert grid.integrate(lambda x: 0.0, [0.0], [1.0], 100, Uniforms())[0] == 0.0
    assert grid.sigma == 0.0
