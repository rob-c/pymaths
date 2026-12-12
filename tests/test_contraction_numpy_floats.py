"""``fmuladd`` of NumPy's doubles, which the elements of a C array are in translated code."""

from __future__ import annotations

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
