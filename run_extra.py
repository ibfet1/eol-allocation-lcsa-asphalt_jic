"""Robustness and validation analyses added after review:
1. external validation of A1-A3 per tonne against independent asphalt EPDs (inverse FORM quantiles);
2. sensitivity of the tyre counterfactual to the marginal kiln fuel (EU MRR factors);
3. regional transferability test with US background data (eGRID 2022, NAPA RAP survey 2022).
All calculations are deterministic (inverse FORM, FORM/SORM, sparse-grid quadrature)."""
import time
import numpy as np
import pandas as pd
import data_sources as ds
import bayes
import model
from bayes import Marginal
from model import evaluate
from reliability import form, inverse_form
from uq import sparse_grid

OUT = "/home/claude/jcp/out/data/"
D = len(ds.PARAM_ORDER)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
transform = bayes.transform

# --------------------------------------------------------------------------------------------- 1. validation
rows = []
for j in ds.ALT_IDS:
    def a13(U, j=j):
        res = evaluate(transform(U), "IT", keep_modules=True)
        inv = res[j]["gens"][0][1]
        return 1000.0 * (inv["A1"] + inv["A2"] + inv["A3"])

    def a3(U, j=j):
        res = evaluate(transform(U), "IT", keep_modules=True)
        return 1000.0 * res[j]["gens"][0][1]["A3"]
    q05, _ = inverse_form(a13, D, 0.05)
    q95, _ = inverse_form(a13, D, 0.95)
    m = a13(np.zeros((D, 1)))[0]
    a05, _ = inverse_form(a3, D, 0.05)
    a95, _ = inverse_form(a3, D, 0.95)
    am = a3(np.zeros((D, 1)))[0]
    rows.append(dict(alt=j, A13_q05=q05, A13_med=m, A13_q95=q95, A3_q05=a05, A3_med=am, A3_q95=a95))
# local-aggregate variant (30 km haul) at posterior medians
agg0 = ds.DIST["agg"]
ds.DIST["agg"] = 30.0
P0 = {k: np.array([v]) for k, v in bayes.nominal().items()}
res = evaluate(P0, "IT", keep_modules=True)
for r in rows:
    inv = res[r["alt"]]["gens"][0][1]
    r["A13_med_local"] = 1000.0 * (inv["A1"][0] + inv["A2"][0] + inv["A3"][0])
ds.DIST["agg"] = agg0
pd.DataFrame(rows).to_csv(OUT + "validation.csv", index=False)
log("validation done")

# --------------------------------------------------------------------------------------------- 2. kiln fuels
LHV, EFT, BIO = ds.ELT["LHV"], ds.ELT["EF_tyre"], ds.ELT["biomass"]
tyre_fossil = EFT * (1 - BIO)
variants = {
    "Pet-coke incl. upstream (base)": LHV * (97.5 + ds.UP_PETROL - tyre_fossil) / 1000.0,
    "Pet-coke, combustion only": LHV * (97.5 - tyre_fossil) / 1000.0,
    "Bituminous coal, combustion only": LHV * (94.6 - tyre_fossil) / 1000.0,
    "Lignite, combustion only": LHV * (101.0 - tyre_fossil) / 1000.0,
    "Natural gas, combustion only": LHV * (56.1 - tyre_fossil) / 1000.0,
}
base_D = ds.ELICITED["D_ELT"]
PAIRS = [("DWR", "DR"), ("DDR", "DR"), ("GWR", "DR"), ("GWR", "S")]
krows = []
for name, mean in variants.items():
    fam, prm, desc, src = base_D
    ds.ELICITED["D_ELT"] = (fam, dict(mean=float(mean), sd=0.18), desc, src)
    bayes.MARGINALS["D_ELT"] = Marginal("D_ELT")
    for mk in ["IT", "ES", "DE"]:
        for a, b in PAIRS:
            g = lambda U, a=a, b=b: (lambda r: r[a]["conseq|ss"] - r[b]["conseq|ss"])(evaluate(transform(U), mk))
            fr = form(g, D)
            krows.append(dict(variant=name, D_ELT=mean, market=mk, pair=f"{a}-{b}", p=fr["p_sorm"], beta=fr["beta"],
                              ok=fr["ok"]))
    log("kiln variant", name, round(mean, 3))
ds.ELICITED["D_ELT"] = base_D
bayes.MARGINALS["D_ELT"] = Marginal("D_ELT")
pd.DataFrame(krows).to_csv(OUT + "kiln_fuel.csv", index=False)

# --------------------------------------------------------------------------------------------- 3. US test
US = dict(label="United States (2022)", psi_a=(98.1 + 0.1) / 105.0, psi_u=(5.8 + 0.8) / 105.0, psi_l=0.2 / 105.0,
          s=(98.1 + 0.1) / 105.0)
EF_EL_IT = model.EF_EL
urows = []
for ctx, ef, mk in [("IT", EF_EL_IT, "IT"), ("DE", EF_EL_IT, "DE"), ("US", 0.3753, US)]:
    model.EF_EL = ef
    Xg, Wg = sparse_grid(3)
    resg = evaluate(transform(Xg), mk)
    for j in ds.ALT_IDS:
        for r in ["cutoff", "EN15804D", "conseq", "conseq_noELT"]:
            urows.append(dict(context=ctx, kind="mean", alt=j, rule=r, value=float(Wg @ resg[j][f"{r}|ss"])))
    for a, b in [("DWR", "DR"), ("DDR", "DR"), ("GWR", "S"), ("DR", "S"), ("DWR", "DDR")]:
        for r in ["cutoff", "EN15804D", "conseq", "conseq_noELT"]:
            g = lambda U, a=a, b=b, r=r: (lambda q: q[a][f"{r}|ss"] - q[b][f"{r}|ss"])(evaluate(transform(U), mk))
            fr = form(g, D)
            urows.append(dict(context=ctx, kind="p", alt=f"{a}-{b}", rule=r, value=fr["p_sorm"]))
    log("regional context", ctx)
model.EF_EL = EF_EL_IT
pd.DataFrame(urows).to_csv(OUT + "us_test.csv", index=False)
log("all extra done")
