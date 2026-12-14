"""
Correlation sensitivity of the probabilistic results (review response).

The 39 inputs are independent in the main analysis. Here selected groups of inputs are correlated through a Gaussian
copula: the germs are U_c = L U with L the Cholesky factor of the normal-space correlation matrix R, and the marginal
distributions are unchanged. FORM/SORM is run in the independent space U, and joint probabilities across pillars use
Phi_k as in the main analysis. Usage: python corr_sens.py MARKET OUTDIR
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from lcsa import lcsa_eval, D_ALL, PRICE_ORDER
from data_sources import PARAM_ORDER
from reliability import form
from run_lcsa import phi_k, lin_event, IND

GERM = PARAM_ORDER + PRICE_ORDER
REC = ["DoA_c", "kap_R", "omega_R", "kap_psi"]
TESTS = {
    "independent (main analysis)": {},
    "rubber service lives, rho = 0.5": {("lam_wet", "lam_dry"): 0.5},
    "rubber service lives, rho = 0.8": {("lam_wet", "lam_dry"): 0.8},
    "RAP and rubber service lives, rho = 0.5": {("lam_RAP", "lam_wet"): 0.5, ("lam_RAP", "lam_dry"): 0.5,
                                                ("lam_wet", "lam_dry"): 0.5},
    "recyclability inputs, rho = 0.5": {(a, b): 0.5 for i, a in enumerate(REC) for b in REC[i + 1:]},
    "binder prices, rho = 0.8": {("p_bit", "p_PMB"): 0.8, ("p_bit", "p_AR"): 0.8, ("p_PMB", "p_AR"): 0.8},
}
PAIRS = [("DWR", "DDR"), ("DWR", "DR"), ("DDR", "DR"), ("DR", "S")]
INDS = ["GWP_EN15804D", "GWP_conseq", "EACsys", "hours"]


def chol(spec):
    R = np.eye(D_ALL)
    for (a, b), rho in spec.items():
        i, j = GERM.index(a), GERM.index(b)
        R[i, j] = R[j, i] = rho
    return np.linalg.cholesky(R)


def run(mkt):
    rows = []
    for name, spec in TESTS.items():
        L = chol(spec)
        cache = {}

        def f(U):
            k = U.tobytes()
            if k not in cache:
                if len(cache) > 64:
                    cache.clear()
                cache[k] = lcsa_eval(L @ U, mkt)
            return cache[k]

        for a, b in PAIRS:
            frs = {}
            for ind in INDS:
                key = IND[ind]
                g = lambda U, a=a, b=b, key=key: f(U)[a][key] - f(U)[b][key]
                probe = g(np.concatenate([np.zeros((D_ALL, 1)), np.eye(D_ALL)], axis=1))
                if np.max(np.abs(probe)) < 1e-12:
                    frs[ind] = None
                    rows.append(dict(market=mkt, test=name, pair=f"{a}-{b}", indicator=ind, p=np.nan, ok=False))
                    continue
                fr = form(g, D_ALL)
                fr["g"] = g
                frs[ind] = fr
                rows.append(dict(market=mkt, test=name, pair=f"{a}-{b}", indicator=ind, p=fr["p_sorm"], ok=fr["ok"]))
            use = [i for i in ("GWP_conseq", "EACsys", "hours") if frs.get(i) is not None]
            A, bs, ps = [], [], []
            for i in use:
                av, _ = lin_event(frs[i], frs[i]["g"])
                A.append(av)
                ps.append(frs[i]["p_sorm"])
                bs.append(stats.norm.ppf(1 - np.clip(frs[i]["p_sorm"], 1e-15, 1 - 1e-15)))
            A = np.array(A)
            R = A @ A.T
            np.fill_diagonal(R, 1.0)
            rows.append(dict(market=mkt, test=name, pair=f"{a}-{b}", indicator="all three (conseq.)",
                             p=phi_k(-np.array(bs), R), ok=all(frs[i]["ok"] for i in use)))
            print(mkt, name, a, b, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mkt, out = sys.argv[1], sys.argv[2]
    run(mkt).to_csv(f"{out}/corr_sens_{mkt}.csv", index=False)
    print("done", mkt)
