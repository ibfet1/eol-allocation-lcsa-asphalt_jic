"""
Second part of the ADP-fossil analysis (same computations as sections 3-4 of run_adpf.py), split so that the
inverse-FORM quantiles of each market can run in parallel:
    python run_adpf_part2.py q IT      # inverse-FORM quantiles for one market
    python run_adpf_part2.py post      # PCE-EVPPI, binder bank, nominal ADP-fossil, merge quantiles, checks
"""
import sys, json
import numpy as np
import pandas as pd
from scipy import stats

from data_sources import ALT_IDS, PARAM_ORDER, MARKETS, PENRM_BIT
from bayes import transform, nominal
from model import evaluate, RULES
from uq import sparse_grid, multi_indices, design_matrix, D, PCE
from reliability import inverse_form
from voi import evppi

OUT = "/home/claude/jcp/out/data/"
RX = RULES + ["conseq_noELT"]

if sys.argv[1] == "q":
    mkt = sys.argv[2]
    cache = {}

    def f(U):
        key = U.tobytes()
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            cache[key] = evaluate(transform(U), mkt)
        return cache[key]

    q = []
    for j in ALT_IDS:
        for r in ["cutoff", "EN15804D", "CFF0.5", "0:100", "conseq"]:
            fun = lambda U, j=j, r=r: f(U)[j][f"{r}_F|ss"]
            q05, _ = inverse_form(fun, D, 0.05)
            q95, _ = inverse_form(fun, D, 0.95)
            q.append(dict(market=mkt, alt=j, rule=r, q05=q05, median=fun(np.zeros((D, 1)))[0], q95=q95))
        print(mkt, j, flush=True)
    pd.DataFrame(q).to_csv(OUT + f"adpf_quantiles_{mkt}.csv", index=False)
    sys.exit(0)

# ---------------------------------------------------------------------------------------------- post
Xg, Wg = sparse_grid(3)
A = multi_indices(D, 4, 2)
Phi_g = design_matrix(Xg, A)
PCES = {}
for mkt in MARKETS:
    res = evaluate(transform(Xg), mkt)
    cols, names = [], []
    for j in ALT_IDS:
        for r in RX:
            cols.append(res[j][f"{r}_F|ss"]); names.append(f"{j}|{r}|ss")
    coef, *_ = np.linalg.lstsq(Phi_g, np.array(cols).T, rcond=None)
    PCES[mkt] = (PCE(A, coef), names)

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

P0 = {k: np.array([v]) for k, v in nominal().items()}
bank, ep = [], []
for mkt in MARKETS:
    res = evaluate(P0, mkt, keep_modules=True)
    gg, gd = res["GWR"]["gens"][-1], res["DWR"]["gens"][-1]
    Mg, Lg, Md, Ld = res["GWR"]["M"], res["GWR"]["L"][0], res["DWR"]["M"], res["DWR"]["L"][0]
    extra = (Mg * gg[0]["bit"][0] / Lg - Md * gd[0]["bit"][0] / Ld) * (P0["PENRE_bit"][0] + PENRM_BIT)
    for r in RX:
        refund = ((res["GWR"]["cutoff_F|ss"][0] - res["GWR"][f"{r}_F|ss"][0])
                  - (res["DWR"]["cutoff_F|ss"][0] - res["DWR"][f"{r}_F|ss"][0]))
        bank.append(dict(market=mkt, rule=r, extra_binder_burden=extra, refund=refund, ratio=refund / extra))
    for j in ALT_IDS:
        rec, inv, rr = res[j]["gens"][0]
        a13 = 1000 * (inv["A1_E"][0] + inv["A2_E"][0] + inv["A3_E"][0] + inv["A1_M"][0])
        ep.append(dict(market=mkt, alt=j, A1_A3=a13, A_C=1000 * rr["cutoff_F"][0], D=1000 * rr["D_F"][0],
                       Y_cutoff=res[j]["cutoff_F|ss"][0], Y_conseq=res[j]["conseq_F|ss"][0]))
pd.DataFrame(bank).to_csv(OUT + "adpf_binder_bank.csv", index=False)
pd.DataFrame(ep).to_csv(OUT + "adpf_nominal.csv", index=False)

try:
    pd.concat([pd.read_csv(OUT + f"adpf_quantiles_{m}.csv") for m in MARKETS]).to_csv(OUT + "adpf_quantiles.csv", index=False)
except FileNotFoundError as e:
    print("quantiles not yet complete:", e)

summ = pd.read_csv(OUT + "adpf_pce_summary.csv")
fj = pd.read_csv(OUT + "adpf_form_joint.csv")
old = pd.read_csv(OUT + "form_pairs.csv")
mm = fj.merge(old[["market", "pair", "rule", "p_sorm"]], on=["market", "pair", "rule"])
RES = dict(loo_max=float(summ["loo"].max()), q2_min=float(summ["q2_val"].min()), n_outputs=int(len(summ)),
           gwp_form_reproduction_maxdiff=float((mm["p_gwp"] - mm["p_sorm"]).abs().max()),
           adpf_form_vs_moment_maxdiff=float((fj["p_adpf"] - fj["p_adpf_moment"]).abs().max()))
json.dump(RES, open(OUT + "adpf_results.json", "w"), indent=2)
print(RES)
