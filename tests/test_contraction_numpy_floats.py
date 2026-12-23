"""``fmuladd`` of NumPy's doubles, which the elements of a C array are in translated code."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pymaths import contraction


@pytest.mark.parametrize("fused", [True, False])
def test_numpys_doubles_are_fused_as_pythons_are(fused, monkeypatch):
    monkeypatch.setattr(contraction, "CONTRACTS", fused)
    a, b, c = 0.1, 10.0, -1.0  # the product is 1 rounded, and 2**-54 over when it is not
    held = contraction.fmuladd(np.float64(a), np.float64(b), np.float64(c))
    assert held == contraction.fmuladd(a, b, c) == (2.0**-54 if fused else 0.0)
    assert contraction.fmuladd(np.float64(1.0), b, c) == 9.0


@pytest.mark.parametrize("held", [np.float32, float])
def test_numpys_floats_are_fused_as_pythons_are(held):
    """A float's product is exact in a double, however the float is held.

    NumPy 2 keeps a NumPy float's product a float, rounding it before the sum;
    the fusion must not rest on the promotion NumPy 1 gave a mixed pair. The
    numbers are one helix step of tree105, where the fused and the twice
    rounded products differ by a float's ulp.
    """
    a, b, c = (held(x) for x in (0.09999167174100876, -0.32422614097595215, 0.00083274953067302704))
    assert contraction.fmaf(a, b, c) == -0.031587164849042892
    # fmuladdf follows the machine: fused where clang contracts, twice rounded where it does not
    if contraction.CONTRACTS:
        assert contraction.fmuladdf(a, b, c) == -0.031587164849042892
    else:
        assert contraction.fmuladdf(a, b, c) == -0.031587161123752594


@pytest.mark.parametrize("count", [1, 4, 5, 1000])
def test_a_few_numbers_are_fused_one_by_one_and_many_at_once_to_the_same_bits(count):
    a, b, c = np.random.default_rng(3).uniform(-1, 1, (3, count))
    found = contraction.fma(a, b, c)
    assert found.tolist() == [contraction.fma(*three) for three in zip(a, b, c, strict=True)]
    assert contraction.fma(a.reshape(-1, 1), 2.0, c[:1]).shape == (count, 1)


def test_an_array_is_fused_by_the_processor_to_the_bits_a_number_at_a_time_gives():
    """Any bit patterns: infinities, NaNs, and products that overflow or go subnormal."""
    bits = np.random.default_rng(5).integers(0, 2**64, (3, 5000), dtype=np.uint64)
    a, b, c = bits.view(np.float64)
    found = contraction.fma(a, b, c)
    threes = zip(*bits.view(np.float64).tolist(), strict=True)
    wanted = [contraction.fma(*three) for three in threes]
    np.testing.assert_array_equal(found, wanted)
    strided = contraction.fma(a[::2], b[:1], c[::-2])
    np.testing.assert_array_equal(strided, contraction._emulated(a[::2], b[:1], c[::-2]))


def test_a_library_with_the_vector_instruction_is_called_for_an_array():
    """``vDSP_vmaD(A, 1, B, 1, C, 1, D, 1, N)``, which is ``D = A*B + C``."""

    def doubles(address, count):
        pointer = ctypes.cast(address, ctypes.POINTER(ctypes.c_double))
        return np.ctypeslib.as_array(pointer, (count,))

    def vector(a, _1, b, _2, c, _3, d, _4, count):
        doubles(d, count)[:] = [
            contraction.fma(*map(float, three))
            for three in zip(doubles(a, count), doubles(b, count), doubles(c, count), strict=True)
        ]

    a, b, c = np.random.default_rng(6).uniform(-1, 1, (3, 4, 5))
    called = contraction._called(vector)
    assert (called(a, b, c) == contraction.fma(a, b, c)).all()
    assert (called(a, b[0], c) == contraction.fma(a, b[0], c)).all()


@pytest.mark.parametrize("fused", [True, False])
def test_the_vector_instruction_is_looked_for_only_where_a_product_is_fused(fused, monkeypatch):
    opened = []
    function = type("Function", (), {})()

    def opens(name):
        opened.append(name)
        return type("Library", (), {"vDSP_vmaD": function})()

    monkeypatch.setattr(contraction, "CONTRACTS", fused)
    monkeypatch.setattr(ctypes, "CDLL", opens)
    found = contraction._vector_fma("Accelerate")
    assert (found is contraction._emulated) is not fused
    assert opened == ["Accelerate"] * fused


def test_without_that_library_an_array_is_fused_by_arithmetic(monkeypatch):
    monkeypatch.setattr(contraction, "CONTRACTS", True)
    assert contraction._vector_fma("/no/such/library") is contraction._emulated
