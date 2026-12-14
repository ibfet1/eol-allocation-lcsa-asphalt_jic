"""
Data for the two 100 % stacked charts (posterior medians, no sampling):
  fig3_contrib.csv      cradle-to-gate (A1-A3) GWP-total and ADP-fossil of each mixture split by process
  fig4_binder_fate.csv  fate of the binder laid in the first course after 1-10 millings, by mixture and market
"""
import numpy as np
import pandas as pd

from data_sources import (ALTS, ALT_IDS, DIST, EF_NG, KG_PER_L_OFF, KG_PER_L_ROAD, MJ_PER_L_DIESEL, EF_EL,
                          PEF_EL, PENRM_BIT, SBS_PENRT, SBS_PENRM, AGG_PENRE, MARKETS, PROC)
from bayes import nominal
from model import recipes, generation_inventory, gwp_CR, penre_CR, is_rubberized, RHO, BASE, evaluate

OUT = "/home/claude/jcp/out/data/"
P = {k: np.array([v]) for k, v in nominal().items()}

# ---------------------------------------------------------------- contribution analysis, A1-A3, generation 1
rows = []
for j in ALT_IDS:
    a = ALTS[j]
    rec = recipes(a, P, G=1)[0]
    rho, h = RHO[a["grad"]], a["h"]
    inv = generation_inventory(a, rec, P, MARKETS["IT"], rho, h)
    bit, sbs, crw, crd, agg, bnd = rec["bit"], rec["sbs"], rec["crw"], rec["crd"], rec["agg"], rec["bnd"]
    elec = P["E_el"] / 1000.0 + (bnd * PROC["E_AR_blend"] / 1000.0 if a["binder"] == "AR" else 0.0)
    loader = PROC["loader"] / 1000.0
    Q = inv["Q_fuel"]
    g = {"Bitumen": bit * P["GWP_bit"], "SBS polymer": sbs * P["GWP_SBS"], "Crumb rubber": (crw + crd) * gwp_CR(P),
         "Aggregate": agg * P["GWP_agg"] / 1000.0, "Transport to plant (A2)": inv["A2"],
         "Burner fuel (A3)": Q * EF_NG / 1000.0, "Electricity and loader (A3)": elec * EF_EL + loader * KG_PER_L_OFF}
    f = {"Bitumen": bit * (P["PENRE_bit"] + PENRM_BIT), "SBS polymer": sbs * SBS_PENRT,
         "Crumb rubber": (crw + crd) * penre_CR(P), "Aggregate": agg * AGG_PENRE / 1000.0,
         "Transport to plant (A2)": inv["A2_E"], "Burner fuel (A3)": Q,
         "Electricity and loader (A3)": elec * 3.6 * PEF_EL + loader * MJ_PER_L_DIESEL}
    gtot = inv["A1"] + inv["A2"] + inv["A3"]
    ftot = inv["A1_E"] + inv["A2_E"] + inv["A3_E"] + inv["A1_M"]
    assert abs(sum(v[0] for v in g.values()) - gtot[0]) < 1e-9, j
    assert abs(sum(v[0] for v in f.values()) - ftot[0]) < 1e-9, j
    for ind, dct, tot, unit in (("GWP", g, gtot, "kg CO2e/t"), ("ADPF", f, ftot, "MJ/t")):
        for proc, v in dct.items():
            rows.append(dict(alt=j, indicator=ind, process=proc, value_per_t=1000 * v[0],
                             share_pct=100 * v[0] / tot[0], total_per_t=1000 * tot[0], unit=unit))
c = pd.DataFrame(rows)
c.to_csv(OUT + "fig3_contrib.csv", index=False)

# ---------------------------------------------------------------- binder fate over successive millings
# Binder laid in the first course is milled at the end of each service life and split by the market shares of
# the mixture (psi_a to asphalt, psi_u to unbound layers, psi_l to landfill). Of the share sent to asphalt, omega*r
# returns to the same road (self-recycling, as in the multi-generation model) and the rest enters other asphalt,
# where it then follows the conventional market shares. Binder in asphalt is split into the share that acts as
# binder (degree of activity) and the share that stays inactive.
K = 10
fate = []
for j in ["DR", "DWR", "GWR"]:
    a = ALTS[j]
    rub = is_rubberized(a)
    r = a["rap"] / 1000.0
    omega = float(P["omega_R"][0]) if rub else 1.0
    doa_road = float(P["DoA_c"][0] * (P["kap_R"][0] if rub else 1.0))
    doa_mkt = float(P["DoA_c"][0])
    for mk, m in MARKETS.items():
        if mk not in ("IT", "ES", "DE"):
            continue
        kp = float(P["kap_psi"][0]) if rub else 1.0
        pa, pu, pl = m["psi_a"] * kp, m["psi_u"] + m["psi_a"] * (1 - kp), m["psi_l"]
        t = min(omega * r, pa)
        o = pa - t
        A, U, Lm = m["psi_a"], m["psi_u"], m["psi_l"]
        R, O, Ub, Lf = 1.0, 0.0, 0.0, 0.0
        for k in range(1, K + 1):
            R, O, Ub, Lf = t * R, o * R + A * O, Ub + pu * R + U * O, Lf + pl * R + Lm * O
            tot = R + O + Ub + Lf
            fate.append(dict(alt=j, market=mk, millings=k,
                             road_active=100 * R * doa_road / tot, road_inactive=100 * R * (1 - doa_road) / tot,
                             other_active=100 * O * doa_mkt / tot, other_inactive=100 * O * (1 - doa_mkt) / tot,
                             unbound=100 * Ub / tot, landfill=100 * Lf / tot, mass_check=tot))
fdf = pd.DataFrame(fate)
fdf.to_csv(OUT + "fig4_binder_fate.csv", index=False)
print(c[c.indicator == "GWP"].pivot(index="alt", columns="process", values="share_pct").round(1).to_string())
print(c[c.indicator == "ADPF"].pivot(index="alt", columns="process", values="share_pct").round(1).to_string())
print(fdf[fdf.millings.isin([1, 2, 3, 5, 10])].round(1).to_string())
