"""
Recomputes the one environmental FORM comparison whose HL-RF iterations did not converge in the main run
(G-WR against D-WR, GWP-total, CFF with A = 0.8, saturated market) and its ADP-fossil companion.

The design point is found as min ||u||^2 subject to g(u) = 0 with SLSQP from three starting points: the HL-RF end
point and two points along the gradient direction at the origin. Deterministic; no sampling. Section S1.11.

Usage: python form_tail_check.py
"""
import numpy as np
from scipy import optimize, stats

from model import evaluate
from bayes import transform
from data_sources import PARAM_ORDER
from reliability import form, _grad

D = len(PARAM_ORDER)


def make(ind, market="IT", a="GWR", b="DWR"):
    def g(U):
        r = evaluate(transform(U), market)
        return r[a][ind] - r[b][ind]
    return g


def tail_check(ind):
    g = make(ind)
    g0 = float(g(np.zeros((D, 1)))[0])
    fr = form(g, D)
    _, gr = _grad(g, np.zeros(D))
    direction = -np.sign(g0) * gr / np.linalg.norm(gr)
    best = None
    for u0 in (fr["u"], 5.0 * direction, 8.0 * direction):
        r = optimize.minimize(lambda u: u @ u, u0, jac=lambda u: 2 * u,
                              constraints=[{"type": "eq", "fun": lambda u: g(u[:, None])[0],
                                            "jac": lambda u: _grad(g, u)[1]}],
                              method="SLSQP", options=dict(maxiter=500, ftol=1e-12))
        res = abs(float(g(r.x[:, None])[0]))
        if r.success and res < 1e-8 and (best is None or np.linalg.norm(r.x) < np.linalg.norm(best.x)):
            best = r
    if best is None:
        return dict(indicator=ind, g0=g0, hlrf_ok=fr["ok"], hlrf_beta=abs(fr["beta"]), slsqp_beta=np.nan,
                    p=np.nan, top_inputs="no root found")
    beta = float(np.linalg.norm(best.x))
    top = np.argsort(-best.x ** 2)[:3]
    return dict(indicator=ind, g0=g0, hlrf_ok=fr["ok"], hlrf_beta=abs(fr["beta"]), slsqp_beta=beta,
                p=float(stats.norm.cdf(-beta)),
                top_inputs="; ".join(f"{PARAM_ORDER[i]} {best.x[i] ** 2 / beta ** 2:.3f}" for i in top))


if __name__ == "__main__":
    import pandas as pd
    rows = [tail_check(ind) for ind in ("CFF0.8|ss", "CFF0.8_F|ss")]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv("form_tail_check.csv", index=False)
