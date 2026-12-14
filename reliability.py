"""
First- and second-order reliability methods (FORM/SORM) and inverse FORM in the standard-normal germ space.
Deterministic optimisation; no sampling.

f(U) must accept U with shape (d, n) and return an array of shape (n,).
"""
import numpy as np
from scipy import optimize, stats


def _grad(f, u, h=1e-4):
    d = u.size
    U = np.repeat(u[:, None], 2 * d + 1, axis=1)
    for i in range(d):
        U[i, 1 + 2 * i] += h
        U[i, 2 + 2 * i] -= h
    F = f(U)
    g0 = F[0]
    grad = (F[1::2] - F[2::2]) / (2 * h)
    return g0, grad


def _hessian(f, u, h=2e-3):
    d = u.size
    # central differences of the (finite-difference) gradient
    H = np.zeros((d, d))
    for i in range(d):
        up, um = u.copy(), u.copy()
        up[i] += h
        um[i] -= h
        H[i] = (_grad(f, up)[1] - _grad(f, um)[1]) / (2 * h)
    return 0.5 * (H + H.T)


def _hlrf(fs, d, tol=1e-7, maxit=200):
    """improved HL-RF (Zhang & Der Kiureghian, 1997) with Armijo line search."""
    u = np.zeros(d)
    g, gr = _grad(fs, u)
    c = 2.0 * np.linalg.norm(u) / max(np.linalg.norm(gr), 1e-12) + 10.0
    for it in range(maxit):
        ng2 = max(gr @ gr, 1e-30)
        d_u = ((gr @ u - g) / ng2) * gr - u
        c = max(c, 2.0 * np.linalg.norm(u) / np.sqrt(ng2) + 10.0)
        merit = lambda v, gv: 0.5 * v @ v + c * abs(gv)
        m0 = merit(u, g)
        step = 1.0
        for _ in range(30):
            un = u + step * d_u
            gn, grn = _grad(fs, un)
            if merit(un, gn) <= m0 - 1e-4 * step * (d_u @ d_u) or step < 1e-4:
                break
            step *= 0.5
        conv = np.linalg.norm(un - u) < tol * max(1.0, np.linalg.norm(un))
        u, g, gr = un, gn, grn
        if conv and abs(g) < 1e-8 * max(1.0, np.linalg.norm(gr)):
            return u, True, it + 1
    return u, abs(g) < 1e-6 * max(1.0, np.linalg.norm(gr)), maxit


def form(f, d, sorm=True, beta_max=8.5):
    """P[f(U) < 0]. Returns dict with beta (signed), pf_form, pf_sorm, design point, alpha (importance)."""
    g0 = f(np.zeros((d, 1)))[0]
    sgn = 1.0 if g0 > 0 else -1.0            # if the origin lies in the event, solve the complement
    fs = lambda U: sgn * f(U)
    u, ok, nit = _hlrf(fs, d)
    beta = np.linalg.norm(u)
    if not ok or beta > beta_max:
        beta = min(beta, beta_max) if ok else beta_max
    p_form = stats.norm.cdf(-beta)
    p_sorm = p_form
    kap = np.zeros(d - 1)
    if sorm and ok and beta < beta_max:
        _, grad = _grad(fs, u)
        H = _hessian(fs, u)
        ng = np.linalg.norm(grad)
        alpha = -grad / ng
        # orthonormal tangent basis T (d x d-1) of the limit-state surface at u*
        M = np.eye(d)
        M[:, 0] = alpha
        Q, _ = np.linalg.qr(M)
        T = Q[:, 1:]
        kap = np.linalg.eigvalsh(T.T @ H @ T / ng)     # main curvatures (Breitung, 1984)
        fac = 1 + beta * kap
        if np.all(fac > 0.05):
            p_sorm = p_form * np.prod(fac ** -0.5)
    alpha_imp = (u / beta) ** 2 if beta > 0 else np.zeros(d)
    p_event_form = p_form if sgn > 0 else 1 - p_form
    p_event_sorm = p_sorm if sgn > 0 else 1 - p_sorm
    return dict(beta=sgn * beta, p_form=p_event_form, p_sorm=p_event_sorm, u=u, alpha2=alpha_imp, ok=ok,
                kappa=kap, nit=nit)


def inverse_form(f, d, q):
    """q-quantile of Y = f(U) by inverse FORM: extremum of f on the sphere ||u|| = |Phi^-1(q)|."""
    b = abs(stats.norm.ppf(q))
    sense = -1.0 if q > 0.5 else 1.0              # maximise for upper tail
    g0, gr = _grad(f, np.zeros(d))
    u0 = -sense * b * gr / max(np.linalg.norm(gr), 1e-30)
    cons = {"type": "eq", "fun": lambda u: u @ u - b * b, "jac": lambda u: 2 * u}
    r = optimize.minimize(lambda u: sense * f(u[:, None])[0], u0, jac=lambda u: sense * _grad(f, u)[1],
                          constraints=[cons], method="SLSQP", options=dict(maxiter=200, ftol=1e-12))
    return f(r.x[:, None])[0], r.x
