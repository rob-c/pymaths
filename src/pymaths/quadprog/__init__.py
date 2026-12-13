"""Convex quadratic programmes, by the primal-dual interior-point methods of OOQP.

What is found is the ``x`` that makes ``c.x + x.Q.x / 2`` least while ``A x = b``, while each
row of ``C x`` stays between its bounds, and while each ``x`` stays between its own. Every bound
may be there or not.

    >>> import numpy as np
    >>> from pymaths.quadprog import Bounds, Problem, solve
    >>> share = Problem(np.zeros(2), np.diag([1.0, 3.0]), Bounds.above(np.zeros(2)),
    ...                 equal=(np.ones((1, 2)), np.ones(1)))
    >>> solve(share).x.round(6).tolist()
    [0.75, 0.25]

The methods are Mehrotra's predictor-corrector and Gondzio's, which corrects a step as many
times as that pays, as Gertz and Wright's OOQP has them (*Object-oriented software for quadratic
programming*, ACM Trans. Math. Softw. 29, 2003). They are worked step for step rather than
handed to a library: an interior point stops at a tolerance, and where within it depends on
every step taken before.
"""

from __future__ import annotations

from .point import Pair, Point
from .problem import Bounds, Problem
from .residual import Residual
from .solvers import (
    Gondzio,
    InteriorPoint,
    Mehrotra,
    Progress,
    Status,
    solve,
)

__all__ = [
    "Bounds",
    "Gondzio",
    "InteriorPoint",
    "Mehrotra",
    "Pair",
    "Point",
    "Problem",
    "Progress",
    "Residual",
    "Status",
    "solve",
]
