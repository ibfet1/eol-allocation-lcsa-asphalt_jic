"""
Second midpoint indicator: ADP-fossil (EN 15804+A2, MJ NCV) carried through the same deterministic pipeline as GWP:
sparse-grid PCE (moments, Sobol indices of pairwise differences), FORM/SORM pairwise probabilities, inverse-FORM
quantiles, PCE-EVPPI, binder-bank refund ratio, and a first-order system-reliability estimate of the probability
that one option is better on BOTH indicators (bivariate normal integral of the two linearised limit states,
evaluated by one-dimensional adaptive quadrature; no sampling).
"""
import json, time
import numpy as np
import pandas as pd
from scipy import stats, integrate

from data_sources import ALT_IDS, PARAM_ORDER, MARKETS, ELT
from bayes import transform, nominal
from model import evaluate, RULES
from uq import sparse_grid, multi_indices, design_matrix, D, PCE
from reliability import form, inverse_form
from voi import evppi

OUT = "/home/claude/jcp/out/data/"
T0 = time.time()
RX = RULES + ["conseq_noELT"]
PAIRS = [("DWR", "DDR"), ("GWR", "GDR"), ("OWR", "ODR"), ("DWR", "DR"), ("DDR", "DR"), ("GWR", "DWR"),
         ("DR", "S"), ("GWR", "S")]
RES = {}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------
# 1. PCE of ADP-fossil outputs (same sparse grid and basis as for GWP)
# ------------------------------------------------------------------------------------------------
Xg, Wg = sparse_grid(3)
Xv, Wv = sparse_grid(2, rule="gaussian")
A = multi_indices(D, 4, 2)
Phi_g, Phi_v = design_matrix(Xg, A), design_matrix(Xv, A)
Qg, _ = np.linalg.qr(Phi_g)
hlev = (Qg ** 2).sum(axis=1)


def outputs(X, mkt):
    res = evaluate(transform(X), mkt)
    cols, names = [], []
    for j in ALT_IDS:
        for r in RX:
            cols.append(res[j][f"{r}_F|ss"]); names.append(f"{j}|{r}|ss")
        for r in ["cutoff", "EN15804D", "conseq"]:
            cols.append(res[j][f"{r}_F|g1"]); names.append(f"{j}|{r}|g1")
    return np.array(cols).T, names


PCES, summ, sob = {}, [], []
for mkt in MARKETS:
    Y, names = outputs(Xg, mkt)
    Yv, _ = outputs(Xv, mkt)
    coef, *_ = np.linalg.lstsq(Phi_g, Y, rcond=None)
    resid = Y - Phi_g @ coef
    loo = ((resid / (1 - hlev)[:, None]) ** 2).mean(axis=0) / Y.var(axis=0)
    val = ((Phi_v @ coef - Yv) ** 2).mean(axis=0) / Yv.var(axis=0)
    pce = PCE(A, coef)
    PCES[mkt] = (pce, names)
    for k, nm in enumerate(names):
        j, r, tag = nm.split("|")
        summ.append(dict(market=mkt, alt=j, rule=r, gen=tag, mean=coef[0, k], sd=np.sqrt(pce.var[k]),
                         loo=loo[k], q2_val=1 - val[k]))
    log(f"PCE ADPF {mkt}: LOO max {loo.max():.2e}, Q2 min {1 - val.max():.5f}")
summ = pd.DataFrame(summ)
summ.to_csv(OUT + "adpf_pce_summary.csv", index=False)
RES["loo_max"], RES["q2_min"] = float(summ["loo"].max()), float(summ["q2_val"].min())

# Sobol indices of pairwise differences
rows = []
for mkt in MARKETS:
    pce, names = PCES[mkt]
    idx = {n: i for i, n in enumerate(names)}
    for (a, b) in PAIRS:
        for r in RX:
            c = pce.c[:, idx[f"{a}|{r}|ss"]] - pce.c[:, idx[f"{b}|{r}|ss"]]
            p = PCE(A, c)
            s1, st = p.sobol()
            for i, prm in enumerate(PARAM_ORDER):
                rows.append(dict(market=mkt, pair=f"{a}-{b}", rule=r, param=prm, S1=s1[i], ST=st[i],
                                 mean=c[0], sd=np.sqrt(p.var)))
pd.DataFrame(rows).to_csv(OUT + "adpf_sobol_differences.csv", index=False)
log("Sobol ADPF done")


# ------------------------------------------------------------------------------------------------
# 2. FORM/SORM for both indicators (true model) and joint probability (first-order system reliability)
# ------------------------------------------------------------------------------------------------
def phi2(h, k, rho):
    """P(Z1 <= h, Z2 <= k) for a standard bivariate normal with correlation rho (1-D adaptive quadrature)."""
    if abs(rho) > 1 - 1e-10:
        return stats.norm.cdf(min(h, k)) if rho > 0 else max(0.0, stats.norm.cdf(h) - stats.norm.cdf(-k))
    s = np.sqrt(1 - rho * rho)
    f = lambda x: stats.norm.pdf(x) * stats.norm.cdf((k - rho * x) / s)
    v, _ = integrate.quad(f, -np.inf, h, epsabs=1e-12, epsrel=1e-10, limit=200)
    return v


cache = {}


def mf(mkt):
    def f(U):
        key = (mkt, U.tobytes())
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[key] = evaluate(transform(U), mkt)
        return cache[key]
    return f


def lin_event(fr):
    """Linearised event {a.U >= b}: unit normal a pointing into the event and signed index b."""
    b = fr["beta"]
    nu = np.linalg.norm(fr["u"])
    a = np.sign(b) * fr["u"] / nu if nu > 1e-12 else np.zeros_like(fr["u"])
    return a, b


rows = []
for mkt in MARKETS:
    f = mf(mkt)
    for (a, b) in PAIRS:
        for r in RX:
            gG = lambda U, a=a, b=b, r=r: f(U)[a][f"{r}|ss"] - f(U)[b][f"{r}|ss"]
            gF = lambda U, a=a, b=b, r=r: f(U)[a][f"{r}_F|ss"] - f(U)[b][f"{r}_F|ss"]
            fG, fF = form(gG, D), form(gF, D)
            aG, bG = lin_event(fG)
            aF, bF = lin_event(fF)
            rho = float(aG @ aF)
            # generalised indices from SORM probabilities, so that the marginals of the joint estimate match
            bGs = stats.norm.ppf(1 - np.clip(fG["p_sorm"], 1e-15, 1 - 1e-15))
            bFs = stats.norm.ppf(1 - np.clip(fF["p_sorm"], 1e-15, 1 - 1e-15))
            capped = max(abs(fG["beta"]), abs(fF["beta"])) >= 8.5 - 1e-9
            p_both = min(fG["p_sorm"], fF["p_sorm"]) if capped else phi2(-bGs, -bFs, rho)
            rho = np.nan if capped else rho
            topF = np.argsort(-fF["alpha2"])[:3]
            rows.append(dict(market=mkt, pair=f"{a}-{b}", rule=r, p_gwp=fG["p_sorm"], p_adpf=fF["p_sorm"],
                             beta_gwp=fG["beta"], beta_adpf=fF["beta"], rho=rho, p_both=p_both,
                             p_tradeoff=max(0.0, fG["p_sorm"] + fF["p_sorm"] - 2 * p_both),
                             ok=bool(fG["ok"] and fF["ok"]),
                             top1=PARAM_ORDER[topF[0]], a1=fF["alpha2"][topF[0]],
                             top2=PARAM_ORDER[topF[1]], a2=fF["alpha2"][topF[1]]))
    log(f"FORM ADPF + joint {mkt} done")
fj = pd.DataFrame(rows)
fj.to_csv(OUT + "adpf_form_joint.csv", index=False)

# cross-check GWP FORM against the stored main-analysis results
old = pd.read_csv(OUT + "form_pairs.csv")
mm = fj.merge(old[["market", "pair", "rule", "p_sorm"]], on=["market", "pair", "rule"])
RES["gwp_form_reproduction_maxdiff"] = float((mm["p_gwp"] - mm["p_sorm"]).abs().max())

# PCE-moment cross-check for ADPF
chk = []
for _, row in fj.iterrows():
    pce, names = PCES[row["market"]]
    idx = {n: i for i, n in enumerate(names)}
    a, b = row["pair"].split("-")
    c = pce.c[:, idx[f"{a}|{row['rule']}|ss"]] - pce.c[:, idx[f"{b}|{row['rule']}|ss"]]
    chk.append(stats.norm.cdf(-c[0] / np.sqrt((c[1:] ** 2).sum())))
fj["p_adpf_moment"] = chk
fj.to_csv(OUT + "adpf_form_joint.csv", index=False)
RES["adpf_form_vs_moment_maxdiff"] = float((fj["p_adpf"] - fj["p_adpf_moment"]).abs().max())

# ------------------------------------------------------------------------------------------------
# 3. Inverse-FORM quantiles of ADP-fossil
# ------------------------------------------------------------------------------------------------
q = []
for mkt in MARKETS:
    f = mf(mkt)
    for j in ALT_IDS:
        for r in ["cutoff", "EN15804D", "CFF0.5", "0:100", "conseq"]:
            fun = lambda U, j=j, r=r: f(U)[j][f"{r}_F|ss"]
            q05, _ = inverse_form(fun, D, 0.05)
            q95, _ = inverse_form(fun, D, 0.95)
            q.append(dict(market=mkt, alt=j, rule=r, q05=q05, median=fun(np.zeros((D, 1)))[0], q95=q95))
    log(f"inverse FORM ADPF {mkt} done")
pd.DataFrame(q).to_csv(OUT + "adpf_quantiles.csv", index=False)

# ------------------------------------------------------------------------------------------------
# 4. EVPPI (dense-graded decision) and binder-bank refund ratio in ADP-fossil terms
# ------------------------------------------------------------------------------------------------
ev = []
for mkt in MARKETS:
    pce, names = PCES[mkt]
    idx = {n: i for i, n in enumerate(names)}
    for dec, alts in {"dense": ["S", "DR", "DWR", "DDR"], "all": ALT_IDS}.items():
        for r in ["conseq", "EN15804D", "cutoff"]:
            cols = [idx[f"{j}|{r}|ss"] for j in alts]
            means = pce.c[0][cols]
            for i, prm in enumerate(PARAM_ORDER):
                ev.append(dict(market=mkt, decision=dec, rule=r, param=prm, evppi=evppi(pce, cols, (i,)),
                               best=alts[int(np.argmin(means))], best_mean=means.min()))
pd.DataFrame(ev).to_csv(OUT + "adpf_evppi.csv", index=False)

from data_sources import PENRM_BIT
P0 = {k: np.array([v]) for k, v in nominal().items()}
bank = []
for mkt in MARKETS:
    res = evaluate(P0, mkt, keep_modules=True)
    gg, gd = res["GWR"]["gens"][-1], res["DWR"]["gens"][-1]
    Mg, Lg, Md, Ld = res["GWR"]["M"], res["GWR"]["L"][0], res["DWR"]["M"], res["DWR"]["L"][0]
    extra = (Mg * gg[0]["bit"][0] / Lg - Md * gd[0]["bit"][0] / Ld) * (P0["PENRE_bit"][0] + PENRM_BIT)
    for r in RX:
        refund = ((res["GWR"]["cutoff_F|ss"][0] - res["GWR"][f"{r}_F|ss"][0])
                  - (res["DWR"]["cutoff_F|ss"][0] - res["DWR"][f"{r}_F|ss"][0]))
        bank.append(dict(market=mkt, rule=r, extra_binder_burden=extra, refund=refund, ratio=refund / extra))
pd.DataFrame(bank).to_csv(OUT + "adpf_binder_bank.csv", index=False)

# nominal EPD-style ADP-fossil per tonne (A1-A3, A-C, D) for the table
ep = []
for mkt in MARKETS:
    res = evaluate(P0, mkt, keep_modules=True)
    for j in ALT_IDS:
        rec, inv, rr = res[j]["gens"][0]
        a13 = 1000 * (inv["A1_E"][0] + inv["A2_E"][0] + inv["A3_E"][0] + inv["A1_M"][0])
        ac = 1000 * rr["cutoff_F"][0]
        ep.append(dict(market=mkt, alt=j, A1_A3=a13, A_C=ac, D=1000 * rr["D_F"][0],
                       Y_cutoff=res[j]["cutoff_F|ss"][0], Y_conseq=res[j]["conseq_F|ss"][0]))
pd.DataFrame(ep).to_csv(OUT + "adpf_nominal.csv", index=False)

json.dump(RES, open(OUT + "adpf_results.json", "w"), indent=2, default=float)
log("ADPF all done", RES)
