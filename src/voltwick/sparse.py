"""Sparse LU factorisation with Markowitz ordering and threshold partial pivoting.

The matrix is a list of row dictionaries ``{column: value}``. The first factorisation
searches for pivots that keep fill-in low (smallest Markowitz product
``(r - 1) * (c - 1)``) among entries that pass a partial-pivoting threshold
``|a| >= u * max|column|``. The pivot sequence is then reused for later matrices with
the same structure, as SPICE does between Newton iterations; if a reused pivot becomes
too small relative to its column, the ordering is searched again.

Works for real and complex values alike.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Generic, TypeVar

from .errors import SingularMatrixError

T = TypeVar("T", float, complex)

PIVOT_THRESHOLD = 1e-3
PIVOT_ABS_MIN = 1e-30


class SingularPivot(SingularMatrixError):
    """Raised when no usable pivot remains; lists the unknowns left unresolved."""

    def __init__(self, rows: list[int], cols: list[int]) -> None:
        self.rows = rows
        self.cols = cols
        super().__init__(f"matrix is singular: no pivot for rows {rows[:8]} / columns {cols[:8]}")


class LUFactor(Generic[T]):
    """One numeric factorisation. ``steps`` holds (pivot_row, pivot_col, U row, L column)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.steps: list[tuple[int, int, dict[int, T], list[tuple[int, T]]]] = []

    def solve(self, b: Sequence[T]) -> list[T]:
        y = list(b)
        for prow, _pcol, _urow, lcol in self.steps:
            yp = y[prow]
            if yp:
                for r, m in lcol:
                    y[r] -= m * yp
        x: list[T] = [y[0] * 0] * self.n if self.n else []
        for prow, pcol, urow, _lcol in reversed(self.steps):
            s = y[prow]
            piv = urow[pcol]
            for c, v in urow.items():
                if c != pcol:
                    s -= v * x[c]
            x[pcol] = s / piv
        return x


class SparseSolver(Generic[T]):
    """Keeps the pivot order between calls so repeated factorisations skip the search."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.order: list[tuple[int, int]] | None = None
        self.searches = 0
        self.refactors = 0

    def factor(self, rows: list[dict[int, T]]) -> LUFactor[T]:
        if self.order is not None:
            lu = _eliminate(rows, self.n, self.order)
            if lu is not None:
                self.refactors += 1
                return lu
        self.searches += 1
        lu, order = _markowitz(rows, self.n)
        self.order = order
        return lu


def _column_index(work: list[dict[int, T]], n: int) -> list[set[int]]:
    cols: list[set[int]] = [set() for _ in range(n)]
    for r, row in enumerate(work):
        for c in row:
            cols[c].add(r)
    return cols


def _markowitz(rows: list[dict[int, T]], n: int) -> tuple[LUFactor[T], list[tuple[int, int]]]:
    work: list[dict[int, T]] = [dict(r) for r in rows]
    cols = _column_index(work, n)
    remaining = set(range(n))
    lu: LUFactor[T] = LUFactor(n)
    order: list[tuple[int, int]] = []
    colmax_cache: dict[int, float] = {}
    for _ in range(n):
        best: tuple[int, int] | None = None
        best_cost = -1
        best_mag = 0.0
        # Visit rows from sparsest to densest; stop once no row can beat the best cost.
        for r in sorted(remaining, key=lambda k: len(work[k])):
            rc = len(work[r]) - 1
            for c, v in work[r].items():
                mag = abs(v)
                if mag <= PIVOT_ABS_MIN:
                    continue
                cmax = colmax_cache.get(c)
                if cmax is None:
                    cmax = max(abs(work[k][c]) for k in cols[c])
                    colmax_cache[c] = cmax
                if mag < PIVOT_THRESHOLD * cmax:
                    continue
                cost = rc * (len(cols[c]) - 1)
                if best is None or cost < best_cost or (cost == best_cost and mag > best_mag):
                    best, best_cost, best_mag = (r, c), cost, mag
            if best is not None and best_cost == 0:
                break
        if best is None:
            left_cols = sorted({c for r in remaining for c in work[r]} | {c for c in range(n) if not cols[c]})
            raise SingularPivot(sorted(remaining), left_cols)
        pr, pc = best
        touched = _pivot_step(work, cols, lu, pr, pc)
        for c in touched:
            colmax_cache.pop(c, None)
        remaining.discard(pr)
        order.append(best)
    return lu, order


def _pivot_step(work: list[dict[int, T]], cols: list[set[int]], lu: LUFactor[T], pr: int, pc: int) -> set[int]:
    urow = work[pr]
    piv = urow[pc]
    lcol: list[tuple[int, T]] = []
    touched = set(urow)
    for c in urow:
        cols[c].discard(pr)
    for r in list(cols[pc]):
        row = work[r]
        m = row.pop(pc) / piv
        lcol.append((r, m))
        for c, uv in urow.items():
            if c == pc:
                continue
            if c in row:
                row[c] -= m * uv
            else:
                row[c] = -m * uv
                cols[c].add(r)
    cols[pc] = set()
    lu.steps.append((pr, pc, urow, lcol))
    return touched


def _eliminate(rows: list[dict[int, T]], n: int, order: list[tuple[int, int]]) -> LUFactor[T] | None:
    """Refactor with a known pivot order; None if a pivot fails the threshold test."""
    work: list[dict[int, T]] = [dict(r) for r in rows]
    cols = _column_index(work, n)
    lu: LUFactor[T] = LUFactor(n)
    for pr, pc in order:
        piv = work[pr].get(pc)
        if piv is None or abs(piv) <= PIVOT_ABS_MIN:
            return None
        colmax = max(abs(work[k][pc]) for k in cols[pc])
        if abs(piv) < PIVOT_THRESHOLD * colmax:
            return None
        _pivot_step(work, cols, lu, pr, pc)
    return lu


def solve(rows: list[dict[int, T]], b: Sequence[T]) -> list[T]:
    """One-shot convenience: factor and solve."""
    solver: SparseSolver[T] = SparseSolver(len(rows))
    return solver.factor(rows).solve(b)
