"""
LCSA results: three pillars (GWP-total and ADP-fossil; agency and system life cycle cost; worker health and safety)
in the extended germ space (22 LCA inputs + 17 price and labour inputs). Deterministic throughout:
  - moments by level-3 Genz-Keister sparse-grid quadrature (94 563 nodes),
  - pairwise probabilities by FORM/SORM on the true model,
  - joint probabilities of being better on k indicators by the first-order system estimate Phi_k(-beta; R),
    R_ij = alpha_i . alpha_j, evaluated by nested adaptive quadrature (no sampling),
  - break-even service-life ratios by root finding at posterior-median inputs, over the substitution rate s in [0, 1].
"""
import itertools, time
import numpy as np
import pandas as pd
from scipy import stats, integrate, optimize, special

from data_sources import ALT_IDS, MARKETS, PARAM_ORDER
from bayes import nominal
from uq import sparse_grid, quad_moments
from reliability import form
from lcsa import (lcsa_eval, lcsa_from_P, nominal_prices, D_ALL, D_LCA, PRICE_ORDER, validation, nominal_residuals)

T0 = time.time()
PAIRS = [("DWR", "DDR"), ("GWR", "GDR"), ("OWR", "ODR"), ("DWR", "DR"), ("DDR", "DR"), ("GWR", "DWR"),
         ("DR", "S"), ("GWR", "S")]
GERM = PARAM_ORDER + PRICE_ORDER


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------
# multivariate normal orthant probabilities, deterministic
# ------------------------------------------------------------------------------------------------
def phi2(h, k, rho):
    """P(Z1 <= h, Z2 <= k), standard bivariate normal with correlation rho, in closed form with Owen's T function
    (Owen, 1956); deterministic."""
    rho = float(np.clip(rho, -0.9999999, 0.9999999))
    h = float(h) if abs(h) > 1e-12 else 1e-12
    k = float(k) if abs(k) > 1e-12 else 1e-12
    s = np.sqrt(1 - rho * rho)
    ah, ak = (k / h - rho) / s, (h / k - rho) / s
    beta = 0.0 if (h * k > 0) else 0.5
    v = 0.5 * stats.norm.cdf(h) + 0.5 * stats.norm.cdf(k) - special.owens_t(h, ah) - special.owens_t(k, ak) - beta
    return float(min(max(v, 0.0), 1.0))


def phi_k(h, R):
    """P(Z_i <= h_i, i = 1..k), Z standard normal with correlation R (k <= 4): closed form for k = 2, recursive
    conditioning on Z_1 with adaptive Gauss-Kronrod quadrature above (deterministic)."""
    h = np.asarray(h, float)
    k = h.size
    if k == 1:
        return float(stats.norm.cdf(h[0]))
    R = np.asarray(R, float)
    if k == 2:
        return phi2(h[0], h[1], R[0, 1])
    r1 = np.clip(R[0, 1:], -0.9999, 0.9999)
    s1 = np.sqrt(1 - r1 ** 2)
    Rc = (R[1:, 1:] - np.outer(r1, r1)) / np.outer(s1, s1)
    Rc = np.clip(Rc, -0.9999999, 0.9999999)
    np.fill_diagonal(Rc, 1.0)
    f = lambda z: stats.norm.pdf(z) * phi_k((h[1:] - r1 * z) / s1, Rc)
    hi = min(h[0], 8.5)
    if hi <= -8.5:
        return 0.0
    v, _ = integrate.quad(f, -8.5, hi, epsabs=1e-9, epsrel=1e-7, limit=200)
    return float(min(max(v, 0.0), 1.0))


def lin_event(fr, g=None):
    """Linearized event {a.U >= b}. When the design point coincides with the origin (beta = 0, e.g. a difference
    whose median is exactly zero), the direction is taken from the gradient of the limit state at the origin."""
    b = fr["beta"]
    nu = np.linalg.norm(fr["u"])
    if nu > 1e-6:
        return np.sign(b) * fr["u"] / nu, b
    if g is None:
        return np.zeros_like(fr["u"]), b
    from reliability import _grad
    g0, gr = _grad(g, np.zeros(fr["u"].size))
    ng = np.linalg.norm(gr)
    return -gr / ng, g0 / ng


# ------------------------------------------------------------------------------------------------
cache = {}


def model(mkt, s_elt=1.0):
    def f(U):
        key = (mkt, s_elt, U.tobytes())
        if key not in cache:
            if len(cache) > 128:
                cache.clear()
            cache[key] = lcsa_eval(U, mkt, s_elt)
        return cache[key]
    return f


IND = {  # indicator key in lcsa_eval output, label
    "GWP_cutoff": "cutoff|ss", "GWP_EN15804D": "EN15804D|ss", "GWP_conseq": "conseq|ss",
    "ADPF_cutoff": "cutoff_F|ss", "ADPF_EN15804D": "EN15804D_F|ss", "ADPF_conseq": "conseq_F|ss",
    "EAC": "EAC", "EACsys": "EACsys", "LCC0": "LCC0", "hours": "hours",
}


def run_moments(markets=("IT", "ES", "DE")):
    X, W = sparse_grid(3, d=D_ALL)
    rows = []
    for mkt in markets:
        r = lcsa_eval(X, mkt)
        for j in ALT_IDS:
            for ind, key in IND.items():
                m, v = quad_moments(r[j][key][:, None], W)
                rows.append(dict(market=mkt, alt=j, indicator=ind, mean=float(m[0]), sd=float(np.sqrt(max(v[0], 0)))))
            for ind in ("acc", "fat"):
                m, v = quad_moments(r[j][ind][:, None], W)
                rows.append(dict(market=mkt, alt=j, indicator=ind, mean=float(m[0]), sd=float(np.sqrt(max(v[0], 0)))))
        log("moments", mkt)
    return pd.DataFrame(rows), int(X.shape[1])


def run_form(markets=("IT", "ES", "DE"), s_elt=1.0, pairs=PAIRS):
    rows, store = [], {}
    for mkt in markets:
        f = model(mkt, s_elt)
        for (a, b) in pairs:
            for ind, key in IND.items():
                if ind == "LCC0":
                    continue
                g = lambda U, a=a, b=b, key=key: f(U)[a][key] - f(U)[b][key]
                probe = g(np.concatenate([np.zeros((D_ALL, 1)), np.eye(D_ALL), -np.eye(D_ALL)], axis=1))
                if np.max(np.abs(probe)) < 1e-12:      # identical by construction (tie): no probability
                    fr = dict(beta=np.nan, p_sorm=np.nan, p_form=np.nan, u=np.zeros(D_ALL),
                              alpha2=np.full(D_ALL, np.nan), ok=False, tie=True)
                else:
                    fr = form(g, D_ALL)
                    fr["tie"] = False
                store[(mkt, a, b, ind)] = fr
                top = np.argsort(-np.nan_to_num(fr["alpha2"], nan=-1))[:3]
                price_share = float(fr["alpha2"][D_LCA:].sum()) if np.isfinite(fr["alpha2"]).all() else np.nan
                rows.append(dict(market=mkt, s_elt=s_elt, pair=f"{a}-{b}", indicator=ind, p=fr["p_sorm"],
                                 p_form=fr["p_form"], beta=fr["beta"], ok=fr["ok"], price_alpha2=price_share,
                                 top1=GERM[top[0]], a1=fr["alpha2"][top[0]], top2=GERM[top[1]], a2=fr["alpha2"][top[1]],
                                 top3=GERM[top[2]], a3=fr["alpha2"][top[2]]))
            log("FORM", mkt, s_elt, a, b)
    return pd.DataFrame(rows), store


SETS = {  # joint events: attributional and market-consistent three-pillar sets, and four-indicator sets
    "3P_cutoff": ("GWP_cutoff", "EAC", "hours"),
    "3P_EN15804D": ("GWP_EN15804D", "EAC", "hours"),
    "3P_conseq": ("GWP_conseq", "EACsys", "hours"),
    "4I_conseq": ("GWP_conseq", "ADPF_conseq", "EACsys", "hours"),
    "4I_EN15804D": ("GWP_EN15804D", "ADPF_EN15804D", "EAC", "hours"),
    "GC_conseq": ("GWP_conseq", "EACsys"),
    "GC_EN15804D": ("GWP_EN15804D", "EAC"),
}


def run_joint(store, markets=("IT", "ES", "DE"), s_elt=1.0, pairs=PAIRS):
    rows = []
    for mkt in markets:
        for (a, b) in pairs:
            for sname, inds in SETS.items():
                inds = tuple(i for i in inds if not store[(mkt, a, b, i)].get("tie", False))
                frs = [store[(mkt, a, b, i)] for i in inds]
                A, bs, ps = [], [], []
                capped = False
                f = model(mkt, s_elt)
                for ind, fr in zip(inds, frs):
                    key = IND[ind]
                    gfun = lambda U, a=a, b=b, key=key: f(U)[a][key] - f(U)[b][key]
                    av, bv = lin_event(fr, gfun)
                    A.append(av)
                    ps.append(fr["p_sorm"])
                    bs.append(stats.norm.ppf(1 - np.clip(fr["p_sorm"], 1e-15, 1 - 1e-15)))
                    capped |= abs(fr["beta"]) >= 8.5 - 1e-9
                A = np.array(A)
                R = A @ A.T
                np.fill_diagonal(R, 1.0)
                p_all = min(ps) if capped else phi_k(-np.array(bs), R)
                p_none = phi_k(np.array(bs), R) if not capped else max(0.0, 1 - max(ps))
                iu = np.triu_indices(len(inds), 1)
                rows.append(dict(market=mkt, s_elt=s_elt, pair=f"{a}-{b}", set=sname, n_ind=len(inds), p_all=p_all, p_none=p_none,
                                 p_tradeoff=1 - p_all - p_none, rho_min=float(R[iu].min()), rho_max=float(R[iu].max()),
                                 rhos=";".join(f"{x:.3f}" for x in R[iu]),
                                 **{f"p_{i}": p for i, p in zip(inds, ps)}))
        log("joint", mkt, s_elt)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
# break-even service-life ratios over the substitution rate s
# ------------------------------------------------------------------------------------------------
def gen_market(s):
    return dict(label=f"s={s:.2f}", psi_a=s, psi_u=1 - s, psi_l=0.0, s=s, src="generic")


def breakeven(s_grid=np.linspace(0, 1, 21)):
    P0 = {k: np.array([v]) for k, v in nominal().items()}
    pr0 = {k: np.array([v]) for k, v in nominal_prices().items()}
    cases = [("DWR", "DR", "lam_wet"), ("DDR", "DR", "lam_dry"), ("GWR", "DR", "lam_wet"), ("DR", "S", "lam_RAP")]
    inds = [("GWP_cutoff", "cutoff|ss", 1.0), ("GWP_EN15804D", "EN15804D|ss", 1.0), ("GWP_conseq_sELT1", "conseq|ss", 1.0),
            ("GWP_conseq_sELT0.44", "conseq|ss", 0.44), ("GWP_conseq_sELT0", "conseq|ss", 0.0),
            ("ADPF_conseq_sELT1", "conseq_F|ss", 1.0), ("ADPF_EN15804D", "EN15804D_F|ss", 1.0),
            ("EAC", "EAC", 1.0), ("EACsys_sELT1", "EACsys", 1.0), ("hours", "hours", 1.0)]
    rows = []
    for (a, b, lam) in cases:
        base = float(P0[lam][0])
        for s in s_grid:
            mk = gen_market(float(s))
            for name, key, se in inds:
                def diff(x):
                    P = dict(P0)
                    P[lam] = np.array([x])
                    r = lcsa_from_P(P, pr0, mk, se)
                    return float(r[a][key][0] - r[b][key][0])
                lo, hi = 0.2, 6.0
                dlo, dhi = diff(lo), diff(hi)
                if dlo * dhi > 0:
                    x = np.nan if dlo > 0 else -np.inf     # never better (nan) / better at any ratio (-inf)
                else:
                    x = optimize.brentq(diff, lo, hi, xtol=1e-6)
                rows.append(dict(case=f"{a}-{b}", param=lam, s=float(s), indicator=name, x_star=x, prior_median=base))
        log("break-even", a, b)
    return pd.DataFrame(rows)
