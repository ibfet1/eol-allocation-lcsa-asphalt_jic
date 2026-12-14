"""
Deterministic uncertainty quantification (no random sampling):
  * Smolyak sparse grid (nested Genz-Keister rule) in the standard-normal germ space
  * Polynomial chaos expansion (orthonormal Hermite basis, total degree p, interaction order <= q)
    fitted by least squares on the sparse-grid nodes
  * analytical moments and Sobol indices from the PCE coefficients
  * validation on an independent (non-nested Gauss-Hermite) sparse grid and by direct sparse quadrature
"""
import itertools
import math
import numpy as np
import chaospy

from data_sources import PARAM_ORDER

D = len(PARAM_ORDER)


def multi_indices(d, p, q_int=2):
    idx = [tuple([0] * d)]
    for k in range(1, q_int + 1):                       # number of active variables
        for vars_ in itertools.combinations(range(d), k):
            for degs in itertools.product(range(1, p + 1), repeat=k):
                if sum(degs) <= p:
                    a = [0] * d
                    for v, dg in zip(vars_, degs):
                        a[v] = dg
                    idx.append(tuple(a))
    return np.array(idx, dtype=int)


def hermite_table(X, p):
    """Orthonormal probabilists' Hermite psi_n(x) for n = 0..p. X: (d, N) -> (p+1, d, N)."""
    H = np.zeros((p + 1,) + X.shape)
    H[0] = 1.0
    if p >= 1:
        H[1] = X
    for n in range(1, p):
        H[n + 1] = X * H[n] - n * H[n - 1]
    for n in range(p + 1):
        H[n] /= math.sqrt(math.factorial(n))
    return H


def design_matrix(X, A):
    p = A.max()
    H = hermite_table(X, p)                    # (p+1, d, N)
    N = X.shape[1]
    Phi = np.ones((N, A.shape[0]))
    for k, a in enumerate(A):
        nz = np.nonzero(a)[0]
        for v in nz:
            Phi[:, k] *= H[a[v], v]
    return Phi


def sparse_grid(level, rule="genz_keister_24", d=D):
    dist = chaospy.Iid(chaospy.Normal(0, 1), d)
    nodes, weights = chaospy.generate_quadrature(level, dist, rule=rule, sparse=True)
    return nodes, weights


class PCE:
    def __init__(self, A, coef):
        self.A, self.c = A, coef               # coef: (P,) or (P, M) for M outputs

    @property
    def mean(self):
        return self.c[0]

    @property
    def var(self):
        return (self.c[1:] ** 2).sum(axis=0)

    def __call__(self, X):
        return design_matrix(X, self.A) @ self.c

    def sobol(self):
        V = self.var
        S1, ST = [], []
        for i in range(self.A.shape[1]):
            only_i = (self.A[:, i] > 0) & (self.A.sum(axis=1) == self.A[:, i])
            with_i = self.A[:, i] > 0
            S1.append((self.c[only_i] ** 2).sum(axis=0) / V)
            ST.append((self.c[with_i] ** 2).sum(axis=0) / V)
        return np.array(S1), np.array(ST)

    def second_order(self, i, k):
        mask = (self.A[:, i] > 0) & (self.A[:, k] > 0) & (self.A.sum(axis=1) == self.A[:, i] + self.A[:, k])
        return (self.c[mask] ** 2).sum(axis=0) / self.var

    def univariate_terms(self, i):
        """indices (rows) and degrees of terms that depend only on variable i."""
        mask = (self.A[:, i] > 0) & (self.A.sum(axis=1) == self.A[:, i])
        return np.nonzero(mask)[0], self.A[mask, i]

    def cond_mean_1d(self, i, x):
        """E[Y | xi_i = x] (exact for the PCE)."""
        rows, degs = self.univariate_terms(i)
        H = hermite_table(np.atleast_2d(x), max(degs.max(), 1))[:, 0, :]      # (p+1, n)
        out = np.repeat(np.atleast_2d(self.c[0]), len(x), axis=0) if self.c.ndim > 1 else np.full(len(x), self.c[0])
        for r, dg in zip(rows, degs):
            if self.c.ndim > 1:
                out = out + np.outer(H[dg], self.c[r])
            else:
                out = out + H[dg] * self.c[r]
        return out

    def cond_mean_2d(self, i, k, xi, xk):
        """E[Y | xi_i, xi_k] on a tensor grid (len(xi) x len(xk)) for each output."""
        rows = np.nonzero(((self.A[:, i] > 0) | (self.A[:, k] > 0))
                          & (self.A.sum(axis=1) == self.A[:, i] + self.A[:, k]))[0]
        p = self.A.max()
        Hi = hermite_table(np.atleast_2d(xi), p)[:, 0, :]
        Hk = hermite_table(np.atleast_2d(xk), p)[:, 0, :]
        out = np.zeros((len(xi), len(xk)) + self.c.shape[1:]) + self.c[0]
        for r in rows:
            term = np.outer(Hi[self.A[r, i]], Hk[self.A[r, k]])
            out = out + (term[..., None] * self.c[r] if self.c.ndim > 1 else term * self.c[r])
        return out


def fit_pce(X, Y, A, weights=None):
    Phi = design_matrix(X, A)
    if weights is not None:
        w = np.sqrt(weights)[:, None]
        coef, *_ = np.linalg.lstsq(Phi * w, Y * (w if Y.ndim > 1 else w[:, 0]), rcond=None)
    else:
        coef, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    # analytical leave-one-out error (OLS hat matrix), Blatman & Sudret (2010)
    Q, R = np.linalg.qr(Phi)
    h = (Q ** 2).sum(axis=1)
    resid = Y - Phi @ coef
    if Y.ndim > 1:
        loo = ((resid / (1 - h)[:, None]) ** 2).mean(axis=0) / Y.var(axis=0)
    else:
        loo = ((resid / (1 - h)) ** 2).mean() / Y.var()
    return PCE(A, coef), loo


def quad_moments(Y, w):
    m = (w[:, None] * Y).sum(axis=0) if Y.ndim > 1 else (w * Y).sum()
    v = (w[:, None] * Y ** 2).sum(axis=0) - m ** 2 if Y.ndim > 1 else (w * Y ** 2).sum() - m ** 2
    return m, v
