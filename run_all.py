"""
Runs the complete analysis and writes all numerical results used in the manuscript.
Deterministic throughout: Bayesian conjugate updating, sparse-grid PCE, FORM/SORM, inverse FORM, PCE-EVPPI.
"""
import json, time, itertools
import numpy as np
import pandas as pd
from scipy import stats

from data_sources import (ALTS, ALT_IDS, SHORT, PARAM_ORDER, PARAM_LABEL, DATA, ELICITED, MARKETS, S_ELT_AVG,
                          RHO, PROC, EF_NG)
from bayes import MARGINALS, transform, nominal
from model import evaluate, RULES, MODULES, apply_rules, recipes, generation_inventory
from uq import sparse_grid, multi_indices, fit_pce, design_matrix, quad_moments, D
from reliability import form, inverse_form
from voi import evppi

OUT = "/home/claude/jcp/out/data/"
T0 = time.time()
RES = {}
RULES_X = RULES + ["conseq_noELT"]


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------
# 1. Bayesian calibration table
# ------------------------------------------------------------------------------------------------
rows = []
for k in PARAM_ORDER:
    m = MARGINALS[k]
    q = m.quantiles()
    if m.kind == "nig":
        d = DATA[k]
        tq = m.t_quantiles()
        rows.append(dict(param=k, label=PARAM_LABEL[k], kind="data (NIG)", unit=d["unit"], n=len(d["values"]),
                         data="; ".join(f"{v:.4g}" for v in d["values"]), sources="; ".join(d["srcs"]),
                         nu=m.post["nu"], q05=q[0], q50=q[1], q95=q[2], t05=tq[0], t95=tq[2]))
    else:
        fam, prm, desc, src = ELICITED[k]
        rows.append(dict(param=k, label=PARAM_LABEL[k], kind=f"elicited ({fam})", unit="", n=0, data="",
                         sources=src, nu=np.nan, q05=q[0], q50=q[1], q95=q[2], t05=np.nan, t95=np.nan))
pd.DataFrame(rows).to_csv(OUT + "bayes_table.csv", index=False)
log("bayes table done")

# ------------------------------------------------------------------------------------------------
# 2. Deterministic EPD tables at posterior medians (per tonne, EN 15804+A2 modules)
# ------------------------------------------------------------------------------------------------
P0 = {k: np.array([v]) for k, v in nominal().items()}
epd_rows = []
for mkt in MARKETS:
    res = evaluate(P0, mkt, keep_modules=True)
    for j in ALT_IDS:
        for tag, gi in (("g1", 0), ("ss", -1)):
            rec, inv, rr = res[j]["gens"][gi]
            row = dict(market=mkt, alt=j, gen=tag)
            for mname in MODULES:
                row[f"GWP_{mname}"] = 1000 * inv[mname][0]
                row[f"PENRE_{mname}"] = 1000 * inv[mname + "_E"][0]
            row["GWP_D"] = 1000 * rr["D"][0]
            row["PENRE_D"] = 1000 * rr["D_E"][0]
            row["PENRM_A1"] = 1000 * inv["A1_M"][0]
            row["PENRM_A5"] = 1000 * inv["A5_M"][0]
            row["PENRM_C3"] = 1000 * inv["C3_M"][0]
            row["SM"] = 1000 * inv["SM"][0]
            row["MFR"] = 1000 * inv["MFR"][0]
            row["NHWD"] = 1000 * inv["NHWD"][0]
            row["bioC"] = 1000 * inv["bioC"][0]
            row["Q_fuel"] = 1000 * inv["Q_fuel"][0]
            row["virgin_bitumen"] = 1000 * rec["bit"][0]
            row["SBS"] = 1000 * rec["sbs"][0]
            row["CR"] = 1000 * (rec["crw"][0] + rec["crd"][0])
            row["beta_out"] = 1000 * rec["beta"][0]
            row["L"] = res[j]["L"][0]
            row["M_kg_m2"] = res[j]["M"]
            for r in RULES_X:
                row[f"Y_{r}"] = res[j][f"{r}|{tag}"][0]
            epd_rows.append(row)
pd.DataFrame(epd_rows).to_csv(OUT + "epd_nominal.csv", index=False)
log("EPD tables done")

# ------------------------------------------------------------------------------------------------
# 3. Sparse-grid PCE per market
# ------------------------------------------------------------------------------------------------
Xg, Wg = sparse_grid(3)
Xv, Wv = sparse_grid(2, rule="gaussian")
A = multi_indices(D, 4, 2)
RES["n_nodes"], RES["n_val"], RES["n_terms"] = int(Xg.shape[1]), int(Xv.shape[1]), int(A.shape[0])
Phi_g = design_matrix(Xg, A)
Phi_v = design_matrix(Xv, A)
Qg, _ = np.linalg.qr(Phi_g)
hlev = (Qg ** 2).sum(axis=1)


def outputs_matrix(X, mkt, s_elt=1.0):
    res = evaluate(transform(X), mkt, s_elt=s_elt)
    cols, names = [], []
    for j in ALT_IDS:
        for r in RULES_X:
            cols.append(res[j][f"{r}|ss"]); names.append(f"{j}|{r}|ss")
        for r in ["cutoff", "conseq", "EN15804D"]:
            cols.append(res[j][f"{r}|g1"]); names.append(f"{j}|{r}|g1")
        for r in ["cutoff", "EN15804D", "0:100", "conseq"]:
            cols.append(res[j][f"{r}_E|ss"]); names.append(f"{j}|{r}_E|ss")
    return np.array(cols).T, names


PCES = {}
summary_rows, sobol_rows = [], []
for mkt in MARKETS:
    Y, names = outputs_matrix(Xg, mkt)
    Yv, _ = outputs_matrix(Xv, mkt)
    coef, *_ = np.linalg.lstsq(Phi_g, Y, rcond=None)
    resid = Y - Phi_g @ coef
    loo = ((resid / (1 - hlev)[:, None]) ** 2).mean(axis=0) / Y.var(axis=0)
    val = ((Phi_v @ coef - Yv) ** 2).mean(axis=0) / Yv.var(axis=0)
    mq, vq = quad_moments(Y, Wg)
    from uq import PCE
    pce = PCE(A, coef)
    PCES[mkt] = (pce, names)
    S1, ST = pce.sobol()
    for k, nm in enumerate(names):
        j, r, tag = nm.split("|")
        summary_rows.append(dict(market=mkt, alt=j, rule=r, gen=tag, mean=coef[0, k], sd=np.sqrt(pce.var[k]),
                                 loo=loo[k], q2_val=1 - val[k], mean_quad=mq[k], sd_quad=np.sqrt(max(vq[k], 0))))
        if tag == "ss" and not r.endswith("_E"):
            for i, p in enumerate(PARAM_ORDER):
                sobol_rows.append(dict(market=mkt, output=f"{j}|{r}", param=p, S1=S1[i, k], ST=ST[i, k]))
    log(f"PCE {mkt}: LOO max {loo.max():.2e}, validation Q2 min {1 - val.max():.5f}")
summ = pd.DataFrame(summary_rows)
summ.to_csv(OUT + "pce_summary.csv", index=False)
pd.DataFrame(sobol_rows).to_csv(OUT + "sobol_outputs.csv", index=False)
RES["pce_loo_max"] = float(summ["loo"].max())
RES["pce_q2_min"] = float(summ["q2_val"].min())
RES["pce_mean_relerr_max"] = float((summ["mean"] / summ["mean_quad"] - 1).abs().max())

# ------------------------------------------------------------------------------------------------
# 4. Sobol indices of key pairwise differences (PCE linearity)
# ------------------------------------------------------------------------------------------------
PAIRS = [("DWR", "DDR"), ("GWR", "GDR"), ("OWR", "ODR"), ("DWR", "DR"), ("DDR", "DR"), ("GWR", "DWR"),
         ("DR", "S"), ("GWR", "S")]
diff_rows = []
for mkt in MARKETS:
    pce, names = PCES[mkt]
    idx = {n: i for i, n in enumerate(names)}
    for (a, b) in PAIRS:
        for r in RULES_X:
            ca, cb = idx[f"{a}|{r}|ss"], idx[f"{b}|{r}|ss"]
            c = pce.c[:, ca] - pce.c[:, cb]
            from uq import PCE as _P
            pd_ = _P(A, c)
            s1, st = pd_.sobol()
            for i, p in enumerate(PARAM_ORDER):
                diff_rows.append(dict(market=mkt, pair=f"{a}-{b}", rule=r, param=p, S1=s1[i], ST=st[i],
                                      mean=c[0], sd=np.sqrt(pd_.var)))
pd.DataFrame(diff_rows).to_csv(OUT + "sobol_differences.csv", index=False)
log("Sobol differences done")

# ------------------------------------------------------------------------------------------------
# 5. FORM / SORM pairwise reversal probabilities on the TRUE model
# ------------------------------------------------------------------------------------------------
form_rows = []
cache = {}


def model_fun(mkt, s_elt=1.0):
    def f(U):
        key = (mkt, s_elt, U.tobytes())
        if key not in cache:
            cache.clear() if len(cache) > 64 else None
            cache[key] = evaluate(transform(U), mkt, s_elt=s_elt)
        return cache[key]
    return f


for mkt in MARKETS:
    mf = model_fun(mkt)
    for (a, b) in PAIRS:
        for r in RULES_X:
            g = lambda U, a=a, b=b, r=r: mf(U)[a][f"{r}|ss"] - mf(U)[b][f"{r}|ss"]
            fr = form(g, D)
            top = np.argsort(-fr["alpha2"])[:3]
            form_rows.append(dict(market=mkt, pair=f"{a}-{b}", rule=r, beta=fr["beta"], p_form=fr["p_form"],
                                  p_sorm=fr["p_sorm"], ok=fr["ok"], nit=fr["nit"],
                                  top1=PARAM_ORDER[top[0]], a1=fr["alpha2"][top[0]],
                                  top2=PARAM_ORDER[top[1]], a2=fr["alpha2"][top[1]],
                                  top3=PARAM_ORDER[top[2]], a3=fr["alpha2"][top[2]]))
    log(f"FORM {mkt} done")
fdf = pd.DataFrame(form_rows)
fdf.to_csv(OUT + "form_pairs.csv", index=False)

# FORM vs PCE-moment cross-check (normal approximation from PCE mean/sd)
chk = []
for _, row in fdf.iterrows():
    pce, names = PCES[row["market"]]
    idx = {n: i for i, n in enumerate(names)}
    a, b = row["pair"].split("-")
    c = pce.c[:, idx[f"{a}|{row['rule']}|ss"]] - pce.c[:, idx[f"{b}|{row['rule']}|ss"]]
    mu, sd = c[0], np.sqrt((c[1:] ** 2).sum())
    chk.append(stats.norm.cdf(-mu / sd))
fdf["p_moment"] = chk
fdf.to_csv(OUT + "form_pairs.csv", index=False)
RES["form_vs_moment_maxdiff"] = float((fdf["p_sorm"] - fdf["p_moment"]).abs().max())
RES["form_vs_sorm_maxdiff"] = float((fdf["p_sorm"] - fdf["p_form"]).abs().max())

# ------------------------------------------------------------------------------------------------
# 6. Inverse-FORM 5 % and 95 % quantiles (true model)
# ------------------------------------------------------------------------------------------------
q_rows = []
for mkt in MARKETS:
    mf = model_fun(mkt)
    for j in ALT_IDS:
        for r in ["cutoff", "EN15804D", "CFF0.5", "0:100", "conseq"]:
            f = lambda U, j=j, r=r: mf(U)[j][f"{r}|ss"]
            q05, _ = inverse_form(f, D, 0.05)
            q95, _ = inverse_form(f, D, 0.95)
            med = f(np.zeros((D, 1)))[0]
            q_rows.append(dict(market=mkt, alt=j, rule=r, q05=q05, median=med, q95=q95))
    log(f"inverse FORM {mkt} done")
pd.DataFrame(q_rows).to_csv(OUT + "quantiles.csv", index=False)

# ------------------------------------------------------------------------------------------------
# 7. EVPPI (PCE) for decision problems
# ------------------------------------------------------------------------------------------------
DECISIONS = {"dense": ["S", "DR", "DWR", "DDR"], "gap": ["S", "DR", "GWR", "GDR"], "open": ["S", "OWR", "ODR"],
             "all": ALT_IDS}
ev_rows = []
for mkt in MARKETS:
    pce, names = PCES[mkt]
    idx = {n: i for i, n in enumerate(names)}
    for dec, alts in DECISIONS.items():
        for r in ["conseq", "EN15804D", "cutoff"]:
            cols = [idx[f"{j}|{r}|ss"] for j in alts]
            means = pce.c[0][cols]
            single = {p: evppi(pce, cols, (i,)) for i, p in enumerate(PARAM_ORDER)}
            top4 = sorted(single, key=lambda k: -single[k])[:4]
            group = evppi(pce, cols, tuple(PARAM_ORDER.index(p) for p in top4))
            for p, v in single.items():
                ev_rows.append(dict(market=mkt, decision=dec, rule=r, param=p, evppi=v, best=alts[int(np.argmin(means))],
                                    best_mean=means.min(), group_top4=group, top4="+".join(top4)))
    log(f"EVPPI {mkt} done")
pd.DataFrame(ev_rows).to_csv(OUT + "evppi.csv", index=False)

# ------------------------------------------------------------------------------------------------
# 8. Allocation regret: choice made with an attributional rule, judged by the consequential benchmark
# ------------------------------------------------------------------------------------------------
reg_rows = []
for mkt in MARKETS:
    pce, names = PCES[mkt]
    idx = {n: i for i, n in enumerate(names)}
    mf = model_fun(mkt)
    for dec, alts in DECISIONS.items():
        cons = np.array([pce.c[0][idx[f"{j}|conseq|ss"]] for j in alts])
        jstar = alts[int(np.argmin(cons))]
        for r in RULES:
            m = np.array([pce.c[0][idx[f"{j}|{r}|ss"]] for j in alts])
            jr = alts[int(np.argmin(m))]
            regret = cons[alts.index(jr)] - cons.min()
            p_worse = np.nan
            if jr != jstar:
                g = lambda U, jr=jr: mf(U)[jstar]["conseq|ss"] - mf(U)[jr]["conseq|ss"]
                p_worse = form(g, D)["p_sorm"]            # P(consequential choice better than rule choice)
            reg_rows.append(dict(market=mkt, decision=dec, rule=r, choice=jr, conseq_choice=jstar, regret=regret,
                                 regret_pct=100 * regret / cons.min(), p_conseq_better=p_worse))
pd.DataFrame(reg_rows).to_csv(OUT + "regret.csv", index=False)
log("regret done")

# ------------------------------------------------------------------------------------------------
# 9. Decision maps over RAP substitution rate s and ELT marginality s_ELT (posterior medians)
# ------------------------------------------------------------------------------------------------
sg = np.linspace(0, 1, 51)
eg = np.linspace(0, 1, 51)
SS, EE = np.meshgrid(sg, eg)
Ng = SS.size
Pg = {k: np.full(Ng, v[0]) for k, v in P0.items()}
mk = dict(psi_a=SS.ravel(), psi_u=np.maximum(0.0, 0.95 - SS.ravel()), psi_l=np.minimum(0.05, 1 - SS.ravel()),
          s=SS.ravel())
resg = evaluate(Pg, mk, s_elt=EE.ravel())
maps = {}
for dec in ["dense", "gap", "all"]:
    vals = np.array([resg[j]["conseq|ss"] for j in DECISIONS[dec]])        # (n_alt, Ng)
    o = np.argsort(vals, axis=0)
    best = np.array([ALT_IDS.index(DECISIONS[dec][k]) for k in o[0]]).reshape(SS.shape)
    srt = np.sort(vals, axis=0)
    margin = (srt[1] - srt[0]).reshape(SS.shape)
    maps[dec] = (best, margin)
np.savez(OUT + "decision_maps.npz", s=sg, e=eg, **{f"{k}_best": v[0] for k, v in maps.items()},
         **{f"{k}_margin": v[1] for k, v in maps.items()})
log("decision maps done")

# ------------------------------------------------------------------------------------------------
# 10. Multi-cycle trajectories (60-year analysis period, posterior medians)
# ------------------------------------------------------------------------------------------------
tr_rows = []
T_RSP = 60.0
for mkt in MARKETS:
    res = evaluate(P0, mkt, keep_modules=True)
    for j in ALT_IDS:
        L, M = res[j]["L"][0], res[j]["M"]
        n_full = int(np.floor(T_RSP / L))
        frac = T_RSP / L - n_full
        gens = res[j]["gens"]
        cum = {r: 0.0 for r in ["cutoff", "EN15804D", "conseq"]}
        for g in range(n_full + 1):
            w = 1.0 if g < n_full else frac
            rec, inv, rr = gens[min(g, len(gens) - 1)]
            for r in cum:
                cum[r] += w * M * rr[r][0]
            tr_rows.append(dict(market=mkt, alt=j, gen=g + 1, t=min((g + 1) * L, T_RSP), weight=w,
                                virgin_bitumen_kg_m2=w * M * rec["bit"][0], binder_out_kg_m2=w * M * rec["beta"][0],
                                rap_in_kg_m2=w * M * rec["r"], own_share=float(np.atleast_1d(rec["omega"])[0]),
                                **{f"cum_{r}": v for r, v in cum.items()}))
pd.DataFrame(tr_rows).to_csv(OUT + "trajectories.csv", index=False)
log("trajectories done")

# ------------------------------------------------------------------------------------------------
# 11. Binder-bank refund ratio (GWR vs DWR)
# ------------------------------------------------------------------------------------------------
bank = []
for mkt in MARKETS:
    res = evaluate(P0, mkt, keep_modules=True)
    g_g, g_d = res["GWR"]["gens"][-1], res["DWR"]["gens"][-1]
    M_g, L_g, M_d, L_d = res["GWR"]["M"], res["GWR"]["L"][0], res["DWR"]["M"], res["DWR"]["L"][0]
    extra = (M_g * (g_g[0]["bit"][0]) / L_g - M_d * (g_d[0]["bit"][0]) / L_d) * P0["GWP_bit"][0]
    for r in RULES + ["conseq_noELT"]:
        refund = ((res["GWR"]["cutoff|ss"][0] - res["GWR"][f"{r}|ss"][0])
                  - (res["DWR"]["cutoff|ss"][0] - res["DWR"][f"{r}|ss"][0]))
        bank.append(dict(market=mkt, rule=r, extra_binder_burden=extra, refund=refund, ratio=refund / extra))
pd.DataFrame(bank).to_csv(OUT + "binder_bank.csv", index=False)

json.dump(RES, open(OUT + "results.json", "w"), indent=2, default=float)
log("all done")
