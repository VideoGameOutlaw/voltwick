import random

import pytest

from voltwick.sparse import SingularPivot, SparseSolver, solve


def dense_solve(A: list[list[complex]], b: list[complex]) -> list[complex]:
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        p = max(range(k, n), key=lambda r: abs(M[r][k]))
        M[k], M[p] = M[p], M[k]
        for r in range(k + 1, n):
            f = M[r][k] / M[k][k]
            for c in range(k, n + 1):
                M[r][c] -= f * M[k][c]
    x = [0j] * n
    for k in reversed(range(n)):
        x[k] = (M[k][n] - sum(M[k][c] * x[c] for c in range(k + 1, n))) / M[k][k]
    return x


@pytest.mark.parametrize("seed", range(5))
def test_random_sparse_matches_dense(seed: int) -> None:
    rng = random.Random(seed)
    n = 40
    rows: list[dict[int, float]] = [{} for _ in range(n)]
    for i in range(n):
        rows[i][i] = rng.uniform(0.5, 2.0)
        for _ in range(3):
            rows[i][rng.randrange(n)] = rng.uniform(-1, 1)
    b = [rng.uniform(-1, 1) for _ in range(n)]
    dense = [[rows[i].get(j, 0.0) for j in range(n)] for i in range(n)]
    ref = dense_solve(dense, b)  # type: ignore[arg-type]
    got = solve(rows, b)
    assert max(abs(a - r) for a, r in zip(got, ref)) < 1e-9


def test_zero_diagonal_needs_pivoting() -> None:
    # MNA with a voltage source has a zero on the diagonal of its branch row.
    rows = [{0: 1e-3, 1: 1.0}, {0: 1.0}]
    assert solve(rows, [0.0, 5.0]) == pytest.approx([5.0, -5e-3])


def test_complex_values() -> None:
    rows = [{0: 1 + 1j, 1: 2}, {0: 3j, 1: 1}]
    b = [1 + 0j, 2 - 1j]
    ref = dense_solve([[1 + 1j, 2], [3j, 1]], b)
    assert solve(rows, b) == pytest.approx(ref)


def test_reordering_is_reused_and_refreshed() -> None:
    s: SparseSolver[float] = SparseSolver(2)
    s.factor([{0: 2.0, 1: 1.0}, {0: 1.0, 1: 3.0}])
    s.factor([{0: 4.0, 1: 1.0}, {0: 1.0, 1: 5.0}])
    assert (s.searches, s.refactors) == (1, 1)
    # A pivot that became tiny forces a fresh search.
    # The reused order pivots on entry (1, 1) first; make it tiny to force a fresh search.
    lu = s.factor([{0: 2.0, 1: 1.0}, {0: 1.0, 1: 1e-40}])
    assert s.searches == 2
    assert lu.solve([1.0, 5.0]) == pytest.approx([5.0, -9.0])


def test_markowitz_keeps_arrow_matrix_sparse() -> None:
    # Arrow matrix: eliminating the dense row/column first would fill everything in.
    n = 30
    rows: list[dict[int, float]] = [{i: 4.0} for i in range(n)]
    for i in range(1, n):
        rows[0][i] = 1.0
        rows[i][0] = 1.0
    lu = SparseSolver[float](n).factor(rows)
    fill = sum(len(u) for _, _, u, _ in lu.steps)
    assert fill <= 3 * n


def test_singular_reports_rows() -> None:
    with pytest.raises(SingularPivot):
        solve([{0: 1.0, 1: 1.0}, {0: 2.0, 1: 2.0}], [1.0, 2.0])
