"""Matrix algorithms step for step, where a library's answer to the same question is another.

NumPy asks LAPACK, and what LAPACK answers is right: an eigenvector may as well point the other
way, and the rounding noise of an inverse is noise. But a programme that writes its eigenvectors
to a file, or prints how far an inverse is from one, shows exactly those. What is here are the
Handbook's algorithms (Wilkinson and Reinsch, 1971) as compiled C++ works them: the same
reflections and rotations in the same order, so the same signs, and each multiply-add rounded as
:mod:`pymaths.contraction` says the machine's compiler rounds it, so the same last digits.
"""

from __future__ import annotations

from .cholesky import decompose_cholesky, invert_cholesky, solve_cholesky
from .cramer import LARGEST, invert_cramer
from .lu import (
    Factors,
    Singular,
    decompose_lu,
    decompose_lu_by_size,
    diagonal_product,
    invert_lu,
    solve_lu,
)
from .principal import PrincipalComponents
from .product import multiply
from .svd import Unsettled, decompose_svd
from .symmetric import eigen_symmetric

__all__ = [
    "LARGEST",
    "Factors",
    "PrincipalComponents",
    "Singular",
    "Unsettled",
    "decompose_cholesky",
    "decompose_lu",
    "decompose_lu_by_size",
    "decompose_svd",
    "diagonal_product",
    "eigen_symmetric",
    "invert_cholesky",
    "invert_cramer",
    "invert_lu",
    "multiply",
    "solve_cholesky",
    "solve_lu",
]
