"""Builds the table rows (as JSON) that the manuscript builder inserts."""
import json
import numpy as np
import pandas as pd
from data_sources import PARAM_ORDER, PARAM_LABEL, DATA, ELICITED

D = "/home/claude/jcp/out/data/"
OUT = {}

UNITS = {"GWP_bit": "kg CO_{2}e kg^{−1}", "PENRE_bit": "MJ kg^{−1}", "GWP_SBS": "kg CO_{2}e kg^{−1}",
         "E_CR": "kWh t^{−1} CR", "GWP_agg": "kg CO_{2}e t^{−1}", "E_el": "kWh t^{−1}", "eta": "–",
         "w_v": "%", "b_c": "%", "L_dense": "yr", "w_R": "%", "dT_W": "K", "DoA_c": "–", "kap_R": "–",
         "omega_R": "–", "kap_psi": "–", "g_open": "–", "lam_RAP": "–", "lam_wet": "–", "lam_dry": "–",
         "f_tr": "L t^{−1} km^{−1}", "D_ELT": "kg CO_{2}e kg^{−1} CR"}
SRC_SHORT = {
    "GWP_bit": "0.530, 0.637, 0.272, 0.510 (4): Eurobitume (2025); Asphalt Institute (Wildnauer et al., 2019); Repsol EPD (AENOR, 2020); ecoinvent 3.8 value used by MPA (2024)",
    "PENRE_bit": "5.1, 13.0 (2): Repsol EPD (AENOR, 2020); Wildnauer et al. (2019)^{b}",
    "GWP_SBS": "4.29 (1): Wildnauer et al. (2019)^{b}",
    "E_CR": "406 (1): CR producer data in Tushar and Giustozzi (2024)",
    "GWP_agg": "5.02, 6.36, 8.43, 3.64, 1.94 (5): EPDs of BRE (2018a, 2018b), EPD-Norge (2021) and EPD International (2021); NAPA inventory (Mukherjee, 2021)",
    "E_el": "3.66, 3.06 (2): NAPA plant survey and baseline plant (Mukherjee, 2021)^{b}",
    "eta": "0.784, 0.781 (2): NAPA plant survey and EPD programme burner fuel (Mukherjee, 2021)^{b}",
    "w_v": "Typically 3–5 % (US EPA, 2000)^{a}",
    "b_c": "4.35–6.30 (20): 13 stockpiles (Mogawer et al., 2020); 7 plants (Castorena et al., 2025)",
    "L_dense": "6-yr friction interval of the case road (Puccini et al., 2019); 4–6 yr for thin HMA overlays (Caltrans, 2026)^{a}",
    "f_tr": "0.028, 0.033 (2): DESNZ (2024); US EPA data in Mukherjee (2021)^{b}",
    "w_R": "Range 2–6 % (Chen and Wang, 2018)^{a}",
    "dT_W": "20–40 K (Puccini et al., 2019); 30 K (Rodríguez-Alloza and Gallego, 2017)^{a}",
    "DoA_c": "50–100 % (Chen and Wang, 2018; Lo Presti et al., 2020)^{a}",
    "kap_R": "Lab recyclability (Lo Presti, 2013; Rodríguez-Fernández et al., 2020)^{a}",
    "omega_R": "15 % AR grindings re-used (Lo Presti, 2013); Giancontieri et al. (2024)^{a}",
    "kap_psi": "No specification evidence; wide prior^{a}",
    "g_open": "8/6 friction-life ratio (Puccini et al., 2019)^{a}",
    "lam_RAP": "RAP and virgin overlays performed about the same over up to 17 years in LTPP SPS-5 (FHWA, 2011)^{a}",
    "lam_wet": "Expected to exceed dense HMA, no numeric value (Caltrans, 2026); equal life (Puccini et al., 2019)^{a}",
    "lam_dry": "Mixed field record: worse than controls to >19 yr (Caltrans, 2005)^{a}",
    "D_ELT": "Derived from EU MRR factors and the tyre biomass fraction (WBCSD, 2011; European Commission, 2018) and the ELT calorific value (Bianco et al., 2021)^{a}",
}
b = pd.read_csv(D + "bayes_table.csv").set_index("param")
rows = []
for k in PARAM_ORDER:
    f = 100 if k in ("w_v", "b_c", "w_R") else 1
    q05, q50, q95 = b.loc[k, "q05"] * f, b.loc[k, "q50"] * f, b.loc[k, "q95"] * f
    fmt = (lambda v: f"{v:.3g}")
    rows.append([PARAM_LABEL[k], UNITS[k], SRC_SHORT[k], fmt(q50), f"{fmt(q05)}–{fmt(q95)}"])
OUT["bayesRows"] = rows

# ---------------------------------------------------------------- EPD table (IT, generation 1, posterior medians)
e = pd.read_csv(D + "epd_nominal.csv")
e = e[(e.market == "IT") & (e.gen == "g1")].set_index("alt")
order = ["S", "DR", "DWR", "DDR", "GWR", "GDR", "OWR", "ODR"]
lab = {"S": "S", "DR": "D-R", "DWR": "D-WR", "DDR": "D-DR", "GWR": "G-WR", "GDR": "G-DR", "OWR": "O-WR", "ODR": "O-DR"}
epd = []
def row(name, vals, fmt="{:.1f}"):
    epd.append([name] + [fmt.format(v) for v in vals])
for m in ["A1", "A2", "A3"]:
    row(f"GWP-total {m}", [e.loc[j, f"GWP_{m}"] for j in order])
row("GWP-total A1–A3", [sum(e.loc[j, f"GWP_{m}"] for m in ["A1", "A2", "A3"]) for j in order])
for m in ["A4", "A5", "C1", "C2", "C3", "C4"]:
    row(f"GWP-total {m}", [e.loc[j, f"GWP_{m}"] for j in order], "{:.2f}" if m in ("C3", "C4") else "{:.1f}")
row("GWP-total D", [e.loc[j, "GWP_D"] for j in order], "{:.2f}")
row("GWP-total A–C", [sum(e.loc[j, f"GWP_{m}"] for m in ["A1", "A2", "A3", "A4", "A5", "C1", "C2", "C3", "C4"]) for j in order])
pre = lambda j: sum(e.loc[j, f"PENRE_{m}"] for m in ["A1", "A2", "A3", "A4", "A5", "C1", "C2", "C3", "C4"])
row("PENRE A–C (MJ)", [pre(j) for j in order], "{:.0f}")
row("ADP-fossil A1–A3 (MJ)", [sum(e.loc[j, f"PENRE_{m}"] for m in ["A1", "A2", "A3"]) + e.loc[j, "PENRM_A1"] for j in order], "{:.0f}")
row("ADP-fossil A–C (MJ)", [pre(j) + e.loc[j, "PENRM_A1"] + e.loc[j, "PENRM_A5"] for j in order], "{:.0f}")
row("PENRM A1+A5 (MJ)", [e.loc[j, "PENRM_A1"] + e.loc[j, "PENRM_A5"] for j in order], "{:.0f}")
row("PENRM C3 (MJ)", [e.loc[j, "PENRM_C3"] for j in order], "{:.0f}")
row("SM (kg)", [e.loc[j, "SM"] for j in order], "{:.0f}")
row("MFR (kg)", [e.loc[j, "MFR"] for j in order], "{:.0f}")
row("NHWD (kg)", [e.loc[j, "NHWD"] for j in order], "{:.0f}")
row("Biogenic C content (kg C)", [e.loc[j, "bioC"] for j in order], "{:.2f}")
OUT["epdRows"] = epd
OUT["epdHead"] = ["Module / indicator"] + [lab[j] for j in order]
json.dump(OUT, open(D + "ms_tables.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(OUT["epdRows"][:4], ensure_ascii=False))

# ---------------------------------------------------------------- Table 4: annualised results
s = pd.read_csv(D + "pce_summary.csv")
q = pd.read_csv(D + "quantiles.csv")
cols = [("IT", "cutoff"), ("DE", "EN15804D"), ("IT", "conseq"), ("DE", "conseq")]
res_rows = []
for j in order:
    rowv = [lab[j]]
    for mk, r in cols:
        m = s[(s.market == mk) & (s.alt == j) & (s.rule == r) & (s.gen == "ss")]["mean"].values[0]
        mS = s[(s.market == mk) & (s.alt == "S") & (s.rule == r) & (s.gen == "ss")]["mean"].values[0]
        qq = q[(q.market == mk) & (q.alt == j) & (q.rule == r)].iloc[0]
        rel = "" if j == "S" else (" (" + f"{100 * (m / mS - 1):+.0f}".replace("-", "\u2212") + " %)")
        rowv.append(f"{m:.2f}{rel}")
        rowv.append(f"{qq.q05:.2f}–{qq.q95:.2f}")
    res_rows.append(rowv)
OUT["resRows"] = res_rows
json.dump(OUT, open(D + "ms_tables.json", "w"), indent=1, ensure_ascii=False)
print(res_rows[:3])

# ---------------------------------------------------------------- Table 5: kiln fuels and US context
k = pd.read_csv(D + "kiln_fuel.csv")
u = pd.read_csv(D + "us_test.csv")
uf = lambda pair: u[(u.context == "US") & (u.kind == "p") & (u.alt == pair) & (u.rule == "conseq")]["value"].values[0]
fmt = lambda v: (">0.99" if v > 0.995 else ("<0.01" if v < 0.005 else f"{v:.2f}"))
rows5 = []
for var in ["Pet-coke incl. upstream (base)", "Pet-coke, combustion only", "Lignite, combustion only",
            "Bituminous coal, combustion only", "Natural gas, combustion only"]:
    x = k[k.variant == var]
    dd = x["D_ELT"].iloc[0]
    row = [var.replace(", combustion only", " (combustion)").replace(" incl. upstream (base)", ", incl. upstream (base case)"),
           f"{dd:.2f}".replace("-", "−")]
    for pair in ["DWR-DR", "DDR-DR"]:
        for mk in ["IT", "ES", "DE"]:
            row.append(fmt(x[(x.pair == pair) & (x.market == mk)]["p"].values[0]))
        row.append(fmt(uf(pair)) if "base" in var else "–")
    rows5.append(row)
for r5 in rows5:
    r5[1] = r5[1] + " kg CO₂e"
    r5[0] = "GWP, " + r5[0][0].lower() + r5[0][1:]
fj5 = pd.read_csv(D + "adpf_form_joint.csv")
for rule, lab, dval in [("conseq", "ADP-fossil, any fossil kiln fuel (base case)", "32.45 MJ"),
                        ("conseq_noELT", "ADP-fossil, biomass or waste fuel", "0 MJ")]:
    row = [lab, dval]
    for pair in ["DWR-DR", "DDR-DR"]:
        for mk in ["IT", "ES", "DE"]:
            row.append(fmt(fj5[(fj5.pair == pair) & (fj5.market == mk) & (fj5.rule == rule)]["p_adpf"].values[0]))
        row.append("–")
    rows5.append(row)
OUT["table5"] = rows5
json.dump(OUT, open(D + "ms_tables.json", "w"), indent=1, ensure_ascii=False)
print(rows5)
