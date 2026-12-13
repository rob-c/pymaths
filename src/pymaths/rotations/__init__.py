"""Rotations, boosts and rigid motions of space, in the arithmetic of ROOT's GenVector.

A rotation is the plain numbers it is kept as - nine of a matrix, four of a quaternion, an axis
and an angle, or three angles - and each way of keeping one is multiplied, inverted and turned
into the others by ROOT's own formulas, rounded where ROOT's compiler rounds them. No class is
here: what a caller's classes hold is handed in and handed back.
"""

from __future__ import annotations

from .affine import *  # noqa: F403
from .affine import __all__ as _affine
from .angles import *  # noqa: F403
from .angles import __all__ as _angles
from .arithmetic import *  # noqa: F403
from .arithmetic import __all__ as _arithmetic
from .boosts import *  # noqa: F403
from .boosts import __all__ as _boosts
from .conversions import *  # noqa: F403
from .conversions import __all__ as _conversions
from .matrices import *  # noqa: F403
from .matrices import __all__ as _matrices
from .quaternions import *  # noqa: F403
from .quaternions import __all__ as _quaternions

__all__ = [*_affine, *_angles, *_arithmetic, *_boosts, *_conversions, *_matrices,
           *_quaternions]  # fmt: skip
