"""Rolke's intervals, against those ROOT 6.40's ``TRolke`` gives for the seven models."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pymaths.limits import Rolke, Setup, rolke
from pymaths.limits.rolke import _log, _passed, cubic_roots

#: How near ROOT's the limits are asked to be. The search repeats ROOT's steps, and the last
#: digits of the chi-square quantile it aims at are rounded another way on arm64.
REL = 1e-11

#: The setups, less the count observed: each model, and where a measurement is nothing.
SETUPS = {
    "1": {"model": 1, "y": 10, "z": 50, "tau": 2.5, "m": 100},
    "1 with no sideband": {"model": 1, "y": 0, "z": 50, "tau": 2.5, "m": 100},
    "2": {"model": 2, "y": 3, "em": 0.9, "tau": 2.5, "sde": 0.05},
    "2 with no sideband": {"model": 2, "y": 0, "em": 0.9, "tau": 2.5, "sde": 0.1},
    "3": {"model": 3, "bm": 5.0, "em": 0.9, "sde": 0.05, "sdb": 0.5},
    "3 with a certain efficiency": {"model": 3, "bm": 5.0, "em": 0.9, "sde": 0.0, "sdb": 0.5},
    "3 with no background": {"model": 3, "bm": 0.0, "em": 0.9, "sde": 0.05, "sdb": 0.5},
    "4": {"model": 4, "y": 7, "tau": 2.5, "e": 0.6},
    "4 with no sideband": {"model": 4, "y": 0, "tau": 2.5, "e": 0.6},
    "5": {"model": 5, "bm": 4.0, "sdb": 1.0, "e": 0.7},
    "5 with no background": {"model": 5, "bm": 0.0, "sdb": 1.0, "e": 0.7},
    "6": {"model": 6, "z": 98, "m": 100, "b": 1.5},
    "7": {"model": 7, "em": 0.8, "sde": 0.1, "b": 2.5},
}

#: ROOT's limits at 90% with nothing observed, which are extrapolated.
NOTHING = {
    "1": (0.0, 0.25068979124517982),
    "1 with no sideband": (0.0, 4.3409040561709968),
    "2": (0.0, 1.0570661265125976),
    "2 with no sideband": (0.0, 2.2231593015035527),
    "3": (0.0, 0.4229860243109082),
    "3 with a certain efficiency": (0.0, 0.33670910407408078),
    "3 with no background": (0.0, 2.3295019888752222),
    "4": (0.0, 1.9730156107901264),
    "4 with no sideband": (0.0, 5.5281029523414951),
    "5": (0.0, 0.0034794238514801335),
    "5 with no background": (0.0, 4.889760216068834),
    "6": (0.0, 0.49980767172861817),
    "7": (0.0, 1.4426355896884835),
}

#: ROOT's limits at 90% with ten observed.
TEN = {
    "1": (2.0280830434240729, 24.281350328465791),
    "1 with no sideband": (19.999814305695228, 20.000165988538967),
    "2": (4.6900476735107937, 16.839409930647737),
    "2 with no sideband": (6.131326222082307, 18.644256874606402),
    "3": (0.62666684732874101, 12.512336149360316),
    "3 with a certain efficiency": (0.7316501537422109, 12.377577230944675),
    "3 with no background": (6.144074197107514, 18.157885324530923),
    "4": (3.9697380957169166, 22.55319457776254),
    "4 with no sideband": (9.430747242110742, 26.899835897023983),
    "5": (1.8572436460184507, 17.611779400277047),
    "5 with no background": (7.571464657471237, 23.326050828848476),
    "6": (4.242002941268602, 14.947421123646205),
    "7": (3.876838062849894, 17.77936368049193),
}

#: ROOT's limits at 95% with five observed, and the signal held at zero or more.
BOUNDED = {
    "1": (0.0, 13.762492283593337),
    "1 with no sideband": (3.9144431700953177, 12.075005327767423),
    "2": (0.056568228946569245, 10.817726959177291),
    "3": (0.0, 6.49007463605734),
    "4 with no sideband": (2.9883418864015514, 17.91072551992902),
    "5": (0.0, 10.01556287530812),
    "6": (0.29896754389147473, 9.4400676281703806),
    "7": (0.0, 10.684911891527854),
}


@pytest.mark.parametrize("name", NOTHING)
def test_nothing_observed_has_roots_extrapolated_limit(name):
    found = Rolke(0.9).limits(Setup(x=0, **SETUPS[name]))
    # The limit is the difference of two nearly equal ones, and their last digits with it.
    assert found == pytest.approx(NOTHING[name], rel=REL, abs=1e-12)


@pytest.mark.parametrize("name", TEN)
def test_ten_observed_have_roots_interval(name):
    assert Rolke(0.9).limits(Setup(x=10, **SETUPS[name])) == pytest.approx(TEN[name], rel=REL)


@pytest.mark.parametrize("name", BOUNDED)
def test_a_signal_held_at_zero_or_more_has_roots_interval(name):
    found = Rolke(0.95, bounding=True).limits(Setup(x=5, **SETUPS[name]))
    assert found == pytest.approx(BOUNDED[name], rel=REL)


def test_an_efficiency_known_exactly_has_roots_interval_as_near_as_its_double_root_allows():
    """The cubic for the efficiency has a double root here, which no arithmetic finds to
    better than the root of its precision: a last digit of the signal moves it by 1e-8."""
    setup = Setup(model=2, x=10, y=3, em=0.9, tau=2.5, sde=0.0)
    expected = (4.953850305580906, 16.59979952321874)
    assert Rolke(0.9).limits(setup) == pytest.approx(expected, rel=1e-6)


def test_every_event_passing_or_none_is_a_binomial_of_one_term():
    """With all of the simulated events passing the likelihood rises to an efficiency of one,
    and with none of them it falls from an efficiency of zero."""
    everything = Setup(model=6, x=5, z=100, m=100, b=1.5)
    almost = Setup(model=6, x=5, z=99, m=100, b=1.5)
    assert Rolke(0.9).limits(everything)[1] == pytest.approx(
        Rolke(0.9).limits(almost)[1], rel=0.05
    )
    assert _passed(0, 100, np.float64(0.25)) == pytest.approx(100 * math.log(0.75))


def test_a_count_far_below_the_background_has_the_limit_of_the_next_that_has_one():
    """Unless the signal is bounded, when the count has a limit of its own."""
    setup = Setup(model=3, x=1, bm=50.0, em=0.9, sde=0.05, sdb=0.5)
    assert Rolke(0.9).limits(setup)[1] > 0
    bounded = Rolke(0.9, bounding=True).limits(setup)
    assert bounded == pytest.approx((0.0, 1.53572), rel=1e-5)


def test_a_model_that_is_not_one_is_refused():
    with pytest.raises(ValueError, match="numbered 1 to 7, and 8 is not one"):
        Rolke().limits(Setup(model=8))


def test_the_background_expected_is_the_sidebands_the_estimate_or_the_known_one():
    assert Setup(model=1, y=10, tau=2.5).background == 4.0
    assert Setup(model=3, bm=5.0).background == 5.0
    assert Setup(model=7, b=2.5).background == 2.5


def test_a_cubics_roots_are_roots_and_in_its_order():
    three = cubic_roots((-6.5, 11.0, -6.0, np.float64(1.1)))
    assert three == pytest.approx(
        (1.2303622956259703, 2.1120915794597419, 0.58463105581427433), rel=1e-15
    )
    assert cubic_roots((1.0, 1.0, 1.0, np.float64(1.0))) == pytest.approx((-1.0, 0.0, 1.0))


def test_the_likelihood_of_no_particular_model_is_not_one():
    from pymaths.limits.rolke import _Likelihood

    likelihood = _Likelihood(Setup(), 1, 0.0)
    for ask in (
        likelihood.estimates,
        lambda: likelihood.suited(1.0),
        lambda: likelihood.measured(0.0, 0.0, 1.0),
    ):
        with pytest.raises(NotImplementedError):
            ask()


def test_a_search_out_of_steps_answers_with_where_it_has_got_to(monkeypatch):
    setup = Setup(x=10, **SETUPS["1"])
    closest = Rolke(0.9).limits(setup)
    monkeypatch.setattr(rolke, "STEPS", 9)
    assert Rolke(0.9).limits(setup) == pytest.approx(closest, rel=0.1)
    assert Rolke(0.9).limits(setup) != closest


def test_a_logarithm_is_cs_where_pythons_would_raise():
    assert _log(np.float64(0.0)) == -math.inf
    assert math.isnan(_log(np.float64(-1.0)))
