"""Principal components by the running covariance: a row at a time, and the matrix diagonalised.

The mean and the covariance are carried along as each row comes (Welford's update, as LINTRA
wrote it), not worked out from the rows at the end: the two agree but for the last digits, and
where one variable is the sum of others an eigenvalue is nothing but last digits.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contraction import fmuladd
from .symmetric import eigen_symmetric

__all__ = ["PrincipalComponents"]


class PrincipalComponents:
    """The components of rows of ``variables`` numbers, of their covariance or, ``normalised``,
    of their correlation: each variable then counts by its spread and not by its unit."""

    def __init__(self, variables: int, normalised: bool = True) -> None:
        self.variables = variables
        self.normalised = normalised
        self.clear()

    def clear(self) -> None:
        """No rows, and nothing found."""
        n = self.variables
        self.rows = 0
        self.trace = 0.0
        self.means, self.sigmas, self.values = np.zeros(n), np.zeros(n), np.zeros(n)
        self.covariance, self.vectors = np.zeros((n, n)), np.zeros((n, n))

    def add(self, row: Any) -> None:
        """One more row, taken into the means and the lower triangle of the covariance."""
        self.rows += 1
        if self.rows == 1:
            self.means[:] = row
            return
        share = 1.0 / self.rows
        kept = 1.0 - share
        self.means[:] = fmuladd(row, share, self.means * kept)
        away = row - self.means
        scaled = away * (1.0 / (self.rows - 1))
        below = np.tril_indices(self.variables)
        self.covariance[below] = fmuladd(
            scaled[below[0]], away[below[1]], self.covariance[below] * kept
        )

    def _normalise(self) -> None:
        """The spreads taken out of the covariance, and what is left divided by its trace: not
        numbers, where no variable varies."""
        for i in range(self.variables):
            spread = self.sigmas[i] = np.sqrt(self.covariance[i, i])
            if self.normalised:
                self.covariance[i, : i + 1] /= spread * self.sigmas[: i + 1]
            self.trace += float(self.covariance[i, i])
        below = np.tril(self.covariance) / self.trace
        self.covariance[:] = below + np.tril(below, -1).T

    def settle(self) -> None:
        """The eigenvalues, as shares of the trace, and the eigenvectors, the largest first."""
        with np.errstate(invalid="ignore", divide="ignore"):
            self._normalise()
        values, self.vectors = eigen_symmetric(self.covariance)
        self.values = np.abs(values)

    def _units(self) -> Any:
        """What a variable is measured in: its spread, or itself."""
        return self.sigmas if self.normalised else np.ones(self.variables)

    def components(self, rows: Any) -> Any:
        """Each row's components: the last axis is the variables', and then the components'."""
        rows, units = np.asarray(rows, dtype=np.float64), self._units()
        found = np.zeros(rows.shape)
        for j in range(self.variables):
            away = rows[..., j : j + 1] - self.means[j]
            found += away * self.vectors[j] / units[j]
        return found

    def restored(self, components: Any, count: int) -> Any:
        """The rows that the first ``count`` of their components stand for."""
        components, units = np.asarray(components, dtype=np.float64), self._units()
        found = np.broadcast_to(self.means, (*components.shape[:-1], self.variables)).copy()
        for j in range(count):
            found = fmuladd(components[..., j : j + 1] * units, self.vectors[:, j], found)
        return found
