"""CLs by pseudo-experiments, against what ROOT 6.40's ``TLimit`` makes of the same seeds."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pyrandom import MersenneTwister

from pymaths.limits import Channel, ConfidenceLevel, observed_statistic, pseudo_experiments, toys
from pymaths.limits.levels import DISCOVERY_ONE_SIDED

#: The last digits differ where two experiments have one statistic, and their weights are
#: summed in the order the sort leaves them, which ROOT's unstable one does not say.
REL = 1e-12


class Generator(MersenneTwister):
    """The Mersenne twister as the toys ask a generator for draws."""

    def rndm(self, n=None):
        return self.random(n)


SIGNAL = np.array([0.3, 1.1, 2.2, 0.0, 0.7, 0.1])
BACKGROUND = np.array([1.5, 8.3, 31.7, 4.4, 0.0, 2.5])
DATA = np.array([1.0, 9.0, 30.0, 5.0, 0.0, 1.0])


def channel(**more):
    return Channel(SIGNAL, BACKGROUND, DATA, 0.1 * SIGNAL, 0.05 * BACKGROUND, **more)


def systematic():
    return channel(
        signal_systematics=(0.1, 0.2), background_systematics=(0.3, 0.05), sources=("lumi", "eff")
    )


def after(draws_by, seed=7):
    """The next draw of a generator once ``draws_by`` has had it, and the levels it made."""
    generator = Generator(seed)
    made = draws_by(generator)
    return made, generator.rndm()


def levels(channels, generator, count=2000, stat=False):
    return ConfidenceLevel(
        observed_statistic(channels), *pseudo_experiments(channels, count, generator, stat)
    )


def counting():
    """Three of signal over five of background, and six seen: ROOT's one-bin form."""
    inside = [np.array([0.0, value, 0.0]) for value in (3.0, 5.0, 6.0)]
    return [Channel(*inside, *(np.sqrt(one) for one in inside[:2]))]


def test_one_bins_levels_are_roots_and_the_generator_is_left_where_roots_is():
    found, following = after(lambda generator: levels(counting(), generator))
    assert found.clb() == 0.6265
    assert found.clsb() == pytest.approx(0.31165703321445554, rel=REL)
    assert found.clsb(from_signal=True) == 0.3015
    assert found.clb(from_signal=True) == pytest.approx(0.62181801637737177, rel=REL)
    assert following == 0.45804044092074037


def test_the_expected_levels_are_roots_at_every_deviation():
    found, _ = after(lambda generator: levels(counting(), generator))
    expected = {
        -2: (0.79469696440487525, 0.988, 0.0075043052409513927),
        -1: (0.44931256153683324, 0.8725, 0.075240973929620328),
        0: (0.19221079201239222, 0.6265, 0.64916763357953133),
        1: (0.046655262619251847, 0.289, 2.2441969413267335),
        2: (0.0034353077173826167, 0.0465, 4.2818054837442689),
    }
    for deviations, (clsb, clb, of_signal) in expected.items():
        assert found.expected_clsb(deviations) == pytest.approx(clsb, rel=REL)
        assert found.expected_clb(deviations) == clb
        assert found.expected_clb_of_signal(deviations) == pytest.approx(of_signal, rel=REL)
    assert found.average_clsb() == pytest.approx(0.19695196890824443, rel=REL)
    assert found.average_cls() == pytest.approx(0.29502667660201021, rel=REL)


def test_contents_moved_by_their_own_errors_are_roots():
    found, following = after(lambda generator: levels([channel()], generator, stat=True), 4357)
    again, _ = after(lambda generator: levels([channel()], generator, stat=True), 4357)
    assert found.clsb() == again.clsb()
    assert 0 < following < 1
    assert found.clb() == pytest.approx(0.384, abs=0.03)


def second_channel():
    """The contents kept in ``float``s, and the two errors of a source the first has too."""
    floats = [np.float64(np.float32(one)) for one in (SIGNAL, BACKGROUND, DATA)]
    return Channel(
        *floats, 0.1 * SIGNAL, 0.05 * BACKGROUND, (0.15,), (0.4,), ("lumi",), np.float32, np.float32
    )


#: The computations ROOT was run with, one after another on one generator: the channels and
#: whether their own errors move them, CLsb, CLb, and the generator's next draw.
IN_TURN = [
    (counting, False, 0.31165703321445554, 0.6265, 0.45804044092074037),
    (lambda: [channel()], True, 0.098061267796389892, 0.384, 0.540587647119537),
    (lambda: [systematic()], False, 0.1384231550714434, 0.578, 0.6993955485522747),
    (lambda: [systematic(), second_channel()], True, 0.054677198676658205, 0.569,
     0.79193220590241253),
]  # fmt: skip


def test_every_way_of_moving_the_contents_follows_one_stream_as_root_does():
    generator = Generator(7)
    for channels, stat, clsb, clb, following in IN_TURN:
        found = levels(channels(), generator, stat=stat)
        # The second channel's errors were kept as ``float`` squares where ROOT read them.
        assert found.clsb() == pytest.approx(clsb, rel=1e-6)
        assert found.clb() == clb
        assert generator.rndm() == following


def test_the_datas_statistic_leaves_out_bins_without_both():
    s, b, d = SIGNAL, BACKGROUND, DATA
    use = [0, 1, 2, 5]
    expected = sum(float(d[at]) * math.log((s[at] + b[at]) / b[at]) for at in use)
    assert observed_statistic([channel()]) == pytest.approx(expected, rel=1e-15)


def test_the_numbers_do_not_depend_on_the_size_of_the_blocks_drawn(monkeypatch):
    def made(generator):
        return pseudo_experiments([systematic()], 60, generator, True)

    whole, following = after(made)
    monkeypatch.setattr(toys, "BLOCK", 7)
    pieces, next_after = after(made)
    assert next_after == following
    for one, other in zip(np.concatenate(whole), np.concatenate(pieces), strict=True):
        assert np.array_equal(one, other)


def test_counts_of_every_size_are_the_generators_own(monkeypatch):
    """By the product of draws, by rejection, as a rounded Gaussian, and none of no mean."""
    means = [0.0, 3.5, 30.0, 2e9, 24.999, 0.2, -1.0]
    reference = Generator(11)
    expected = [int(reference.poisson(mean)) if mean > 0 else 0 for mean in means]
    draws = toys._Draws(Generator(11))
    assert draws.complete(lambda: [draws.count(mean) for mean in means]) == expected
    monkeypatch.setattr(toys, "DOUBTFUL", math.inf)
    doubtful = toys._Draws(Generator(11))
    assert doubtful.complete(lambda: [doubtful.count(mean) for mean in means]) == expected


def test_a_systematic_that_would_leave_nothing_is_tossed_again():
    """An error as large as the background itself is past the cut about one time in five."""
    wide = channel(signal_systematics=(0.0,), background_systematics=(1.0,), sources=("bg",))
    generator = Generator(3)
    reference = Generator(3)
    mover = toys._Mover([wide], toys._Contents.of([wide]), False)
    draws = toys._Draws(generator)
    tossed = [draws.complete(lambda: mover._scales(draws))[0] for _ in range(200)]
    normals = [value for value in reference.gaus(n=400).tolist() if not value < -0.9]
    assert [background for _, background in tossed] == normals[:200]
    assert {signal for signal, _ in tossed} == {0.0}


def test_no_experiments_draw_nothing():
    (background, _), (signal, _) = pseudo_experiments(counting(), 0, Generator(5))
    assert len(background) == len(signal) == 0


def test_a_discovery_is_as_likely_as_the_experiments_that_weigh_so_little_together():
    """Of ten experiments with a signal the three greatest statistics weigh 1e-4 each."""
    statistics = np.arange(10.0)
    weights = np.where(statistics >= 7, 1e3, 1.0)
    level = ConfidenceLevel(5.0, (statistics, weights), (statistics, weights))
    assert level.discovery_probability(DISCOVERY_ONE_SIDED[0]) == 0.3
    assert level.discovery_probability(1e-9) == 0.0
    assert level.discovery_probability(10.0) == 0.9


def test_nothing_under_the_data_is_a_level_of_zero():
    ones = np.ones(4)
    level = ConfidenceLevel(-1.0, (np.arange(4.0), ones), (np.arange(4.0), ones))
    assert level.clb() == level.clsb() == level.clb(True) == level.clsb(True) == 0.0
