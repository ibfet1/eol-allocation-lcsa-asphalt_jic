"""
Expected value of partial perfect information (EVPPI) computed deterministically from PCE surrogates.
For a decision 'choose the alternative with the lowest expected impact', with impacts Y_j(xi):
    EVPPI(S) = min_j E[Y_j] - E_{xi_S}[ min_j E[Y_j | xi_S] ]
E[Y_j | xi_S] is read directly from the PCE (terms depending only on variables in S); the outer expectation is a
Gauss-Hermite tensor quadrature.
"""
import itertools
import numpy as np
from uq import hermite_table


def _gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def cond_mean_subset(pce, S, grid):
    """E[Y|xi_S] for points grid (len(S), n) -> (n, M)."""
    A, c = pce.A, pce.c
    S = list(S)
    others = [k for k in range(A.shape[1]) if k not in S]
    mask = (A[:, others].sum(axis=1) == 0)
    rows = np.nonzero(mask)[0]
    p = A.max()
    H = hermite_table(grid, p)                         # (p+1, |S|, n)
    n = grid.shape[1]
    Phi = np.ones((n, rows.size))
    for jj, r in enumerate(rows):
        for si, v in enumerate(S):
            if A[r, v] > 0:
                Phi[:, jj] *= H[A[r, v], si]
    return Phi @ c[rows]


def evppi(pce, cols, S, n1d=None):
    """pce: multi-output PCE; cols: indices of the decision alternatives; S: tuple of germ indices."""
    k = len(S)
    n1d = n1d or {1: 120, 2: 48, 3: 24, 4: 14}[k]
    x, w = _gh(n1d)
    grids = np.array(list(itertools.product(x, repeat=k))).T
    ws = np.prod(np.array(list(itertools.product(w, repeat=k))), axis=1)
    cm = cond_mean_subset(pce, S, grids)[:, cols]
    mu = pce.c[0][cols]
    return float(mu.min() - (ws * cm.min(axis=1)).sum())
