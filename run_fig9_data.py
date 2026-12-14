"""Data for Fig. 9a,b (no sampling): distribution of the consequential GWP difference D-DR - D-R and D-WR - D-R
at the three RAP markets for s_ELT = 1 and 0.44, as FORM estimates of the CDF on a grid of thresholds
(density = derivative of the CDF), plus FORM/SORM probabilities that the rubberized option is better."""
import time, numpy as np, pandas as pd
from scipy import stats
from bayes import transform
from model import evaluate
from data_sources import MARKETS, PARAM_ORDER
from reliability import form
D = len(PARAM_ORDER); H = 1e-4
OUT = "/home/claude/jcp/out/data/"
PAIRS = [("DDR", "DR"), ("DWR", "DR")]


def batched_eval(U, mk, selt):
    return evaluate(transform(U), mk, s_elt=selt)


def batched_form(problems, maxit=40, tol=1e-7):
    """problems: list of dict(mk=dict of scalars, selt=float, a=, b=, t=threshold). Event: (Y_a - Y_b) - t < 0.
    Plain HL-RF, vectorised over problems; returns beta (signed), p_event, converged flag."""
    M = len(problems)
    mk_keys = ["psi_a", "psi_u", "psi_l", "s"]
    def gfun(Ucols):            # Ucols: (D, M, k) -> g (M, k)
        k = Ucols.shape[2]
        U = Ucols.reshape(D, M * k)
        mk = {key: np.repeat([p["mk"][key] for p in problems], k) for key in mk_keys}
        selt = np.repeat([p["selt"] for p in problems], k)
        res = batched_eval(U, mk, selt)
        out = np.empty(M * k)
        for (a, b) in set((p["a"], p["b"]) for p in problems):
            idx = np.repeat([p["a"] == a and p["b"] == b for p in problems], k)
            out[idx] = (res[a]["conseq|ss"] - res[b]["conseq|ss"])[idx]
        t = np.repeat([p["t"] for p in problems], k)
        return (out - t).reshape(M, k)
    def grad(u):                # u: (D, M)
        C = np.repeat(u[:, :, None], 2 * D + 1, axis=2)
        for i in range(D):
            C[i, :, 1 + 2 * i] += H
            C[i, :, 2 + 2 * i] -= H
        G = gfun(C)
        return G[:, 0], (G[:, 1::2] - G[:, 2::2]).T / (2 * H)     # (M,), (D, M)
    u = np.zeros((D, M))
    g0, gr = grad(u)
    sgn = np.where(g0 > 0, 1.0, -1.0)
    g, gr = g0 * sgn, gr * sgn
    conv = np.zeros(M, bool)
    for it in range(maxit):
        ng2 = np.maximum((gr * gr).sum(0), 1e-30)
        un = ((gr * u).sum(0) - g) / ng2 * gr
        step = np.linalg.norm(un - u, axis=0)
        u = np.where(conv[None, :], u, un)
        gn, grn = grad(u)
        g, gr = gn * sgn, grn * sgn
        conv = conv | ((step < tol * np.maximum(1, np.linalg.norm(u, axis=0))) &
                       (np.abs(g) < 1e-8 * np.maximum(1, np.linalg.norm(gr, axis=0))))
        if conv.all():
            break
    beta = np.minimum(np.linalg.norm(u, axis=0), 8.5)
    pf = stats.norm.cdf(-beta)
    p_event = np.where(sgn > 0, pf, 1 - pf)
    return sgn * beta, p_event, conv, it + 1


if __name__ == "__main__":
    t0 = time.time()
    # ---------------------------------------------------------------- (2) market-point distributions
    pts = [(m, e) for m in ["IT", "ES", "DE"] for e in (1.0, 0.44)]
    dist_rows, pt_rows = [], []
    for (a, b) in PAIRS:
        for (m, e) in pts:
            mk = {k: MARKETS[m][k] for k in ["psi_a", "psi_u", "psi_l", "s"]}
            f = lambda U: (lambda R: R[a]["conseq|ss"] - R[b]["conseq|ss"])(evaluate(transform(U), mk, s_elt=e))
            fr = form(f, D, sorm=True)
            # linearisation at the origin sets the threshold range
            Z = np.zeros((D, 2 * D + 1))
            for i in range(D):
                Z[i, 1 + 2 * i] += H; Z[i, 2 + 2 * i] -= H
            F = f(Z); mu = F[0]; sd = np.linalg.norm((F[1::2] - F[2::2]) / (2 * H))
            pt_rows.append(dict(pair=f"{a}-{b}", market=m, s_elt=e, median=mu, sd_lin=sd,
                                p_better_form=fr["p_form"], p_better_sorm=fr["p_sorm"]))
            ts = mu + sd * np.linspace(-4.5, 4.5, 91)
            probs = [dict(mk=mk, selt=e, a=a, b=b, t=t) for t in ts]
            beta, p, ok, nit = batched_form(probs)
            for t, pp, oo in zip(ts, p, ok):
                dist_rows.append(dict(pair=f"{a}-{b}", market=m, s_elt=e, t=t, cdf=pp, conv=oo))
            print(f"dist {a}-{b} {m} {e}: P(better) form {fr['p_form']:.3f} sorm {fr['p_sorm']:.3f}; "
                  f"cdf conv {ok.mean():.2f}; {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(dist_rows).to_csv(OUT + "fig9_market_cdf.csv", index=False)
    pd.DataFrame(pt_rows).to_csv(OUT + "fig9_market_points.csv", index=False)
    print("done", round(time.time() - t0), "s")
