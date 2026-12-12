"""Confidence limits on a small signal, by the three classical methods.

:mod:`~pymaths.limits.feldman` orders outcomes by likelihood ratio, as Feldman and Cousins do;
:mod:`~pymaths.limits.rolke` profiles the uncertain background and efficiency out of a
likelihood, as Rolke, Lopez and Conrad do; and :mod:`~pymaths.limits.toys` makes the
pseudo-experiments that :mod:`~pymaths.limits.levels` reads CLs from, as Junk does.
"""

from .feldman import FeldmanCousins
from .levels import ConfidenceLevel
from .rolke import Rolke, Setup
from .toys import Channel, observed_statistic, pseudo_experiments

__all__ = [
    "Channel",
    "ConfidenceLevel",
    "FeldmanCousins",
    "Rolke",
    "Setup",
    "observed_statistic",
    "pseudo_experiments",
]
