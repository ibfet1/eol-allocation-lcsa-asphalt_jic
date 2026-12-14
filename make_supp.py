"""Builds Supplementary_material.docx (tables S1-S17) and Supplementary_data.xlsx from the result files."""
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import data_sources as ds
from bayes import MARGINALS

D = "/home/claude/jcp/out/data/"
import os
OUT = os.environ.get("OUT", "/home/claude/jcp/submission/")
LAB = ds.SHORT
RULE = {"cutoff": "Cut-off", "EN15804D": "EN 15804 A–C+D", "0:100": "0:100", "CFF0.5": "CFF A=0.5",
        "CFF0.2": "CFF A=0.2", "CFF0.8": "CFF A=0.8", "conseq": "Consequential", "conseq_noELT": "Consequential, RAP only"}
MK = {"IT": "Saturated (IT)", "ES": "Intermediate (ES)", "DE": "Constrained (DE)"}
ALTS = ["S", "DR", "DWR", "DDR", "GWR", "GDR", "OWR", "ODR"]

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.space_after = Pt(2)
st.paragraph_format.line_spacing = 1.0
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(2.0))


def border(cell, top=False, bottom=False):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side, on in (("top", top), ("left", False), ("bottom", bottom), ("right", False)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single" if on else "nil")
        if on:
            e.set(qn("w:sz"), "6")
            e.set(qn("w:color"), "000000")
        b.append(e)
    tcPr.append(b)


def heading(text, size=12):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    return p


def para(text, size=10, italic=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.italic = italic
    return p


def table(caption, df, widths=None, size=8, note=None):
    p = doc.add_paragraph()
    r = p.add_run(caption)
    r.bold = True
    r.font.size = Pt(10)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.autofit = True
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        rr = cell.paragraphs[0].add_run(str(c))
        rr.bold = True
        rr.font.size = Pt(size)
        border(cell, top=True, bottom=True)
    n = len(df)
    for k, (_, row) in enumerate(df.iterrows()):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            rr = cells[i].paragraphs[0].add_run("" if (isinstance(v, float) and np.isnan(v)) else str(v))
            rr.font.size = Pt(size)
            border(cells[i], bottom=(k == n - 1))
    if widths:
        t.autofit = False
        tot = sum(widths)
        widths = [w * 25.0 / tot for w in widths]
        grid = t._tbl.tblGrid
        for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * 567)))
        for i, col in enumerate(t.columns):
            col.width = Cm(widths[i])
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    if note:
        para(note, size=8, italic=True)
    doc.add_paragraph()


f3 = lambda v: f"{v:.3g}"
heading("Supplementary material", 14)
para("A multi-cycle probabilistic life cycle assessment of rubberized and reclaimed asphalt wearing courses "
     "under alternative end-of-life allocation and tyre fates", 11, italic=True)
para("Contents: S1 published data and Bayesian calibration; S2 elicited priors; S3 fixed inventory data and factors; "
     "S4 EPD-style results by module for all markets and generations; S5 surrogate accuracy; S6 annualized results "
     "for all rules and markets; S7 FORM/SORM rank-reversal probabilities; S8 EVPPI; S9 external validation; S10 kiln-fuel "
     "variants; S11–S12 US transferability test; S13–S16 ADP-fossil (annualized results, credible intervals, "
     "single-indicator and joint probabilities, binder bank and EVPPI). All numerical results are also "
     "provided in Supplementary_data.xlsx, and the code is provided in model_code.zip.", 10)

# S1 ---------------------------------------------------------------------------------------------
rows = []
for k in ds.PARAM_ORDER:
    if k not in ds.DATA:
        continue
    dd, pr = ds.DATA[k], ds.PRIORS_NIG[k]
    m = MARGINALS[k]
    q = m.quantiles((0.05, 0.5, 0.95))
    tq = m.t_quantiles()
    for i, (v, s) in enumerate(zip(dd["values"], dd["srcs"])):
        rows.append({"Input": ds.PARAM_LABEL[k] if i == 0 else "", "Unit": dd["unit"] if i == 0 else "",
                     "Value": f"{v:.4g}", "Source": s,
                     "Prior (μ0, k0, a0, s0; scale)": f"{pr['mu0']:.3g}, {pr['k0']}, {pr['a0']}, {pr['s0']}; {dd['scale']}" if i == 0 else "",
                     "Posterior predictive median [5–95 %] (normal)": f"{f3(q[1])} [{f3(q[0])}–{f3(q[2])}]" if i == 0 else "",
                     "Student-t 5–95 %": f"{f3(tq[0])}–{f3(tq[2])}" if i == 0 else "",
                     "ν": f"{m.post['nu']:.0f}" if i == 0 else ""})
table("Table S1. Published inventory values, priors and posterior predictive distributions of the nine data-driven inputs "
      "(conjugate Normal–Inverse-Gamma model on the transformed scale).", pd.DataFrame(rows),
      widths=[3.2, 2.0, 1.4, 9.0, 3.6, 4.0, 2.4, 0.8], size=7,
      note="All values are taken from the original inventory documents. Conversions: short tons and Btu to SI units; "
           "PENRE of bitumen = total non-renewable primary energy (Repsol EPD: ADPF; Asphalt Institute: PED) minus feedstock "
           "energy 40.2 MJ/kg; SBS GWP = (0.765 - 0.965 x 0.637)/0.035 from the Asphalt Institute 3.5 % SBS and unmodified "
           "binders; burner fuel = NAPA total plant energy minus electricity and equipment diesel; truck factors divided by "
           "2.72 (combustion) or 3.10 (well-to-wheel) kg CO2e per L diesel.")

# S2 ---------------------------------------------------------------------------------------------
rows = []
for k in ds.PARAM_ORDER:
    if k in ds.DATA:
        continue
    fam, prm, desc, src = ds.ELICITED[k]
    q = MARGINALS[k].quantiles((0.05, 0.5, 0.95))
    rows.append({"Input": ds.PARAM_LABEL[k], "Description": desc, "Family": fam,
                 "Parameters": ", ".join(f"{a}={b:.4g}" for a, b in prm.items()),
                 "Median [5–95 %]": f"{f3(q[1])} [{f3(q[0])}–{f3(q[2])}]", "Basis": src})
table("Table S2. Elicited priors (no likelihood data).", pd.DataFrame(rows), widths=[3.0, 5.5, 2.2, 5.5, 3.5, 6.5], size=7)

# S3 ---------------------------------------------------------------------------------------------
P = ds.PROC
rows = [
    ("Production temperature, neat / PMB / AR (°C)", "165 / 175 / 180", "Case data (Puccini et al., 2019); Rodríguez-Alloza and Gallego (2017)"),
    ("AR superheating (K); AR blending electricity (kWh/t AR)", "40; 2.63", "Lo Presti (2013); case data (Puccini et al., 2019)"),
    ("Specific heats aggregate / binder / water / steam (kJ/kg K); latent heat (kJ/kg)",
     f"{P['c_agg']:.3f} / {P['c_bin']:.3f} / {P['c_w']:.3f} / {P['c_steam']:.3f}; {P['Lv']:.0f}", "Heat balance of Chen and Wang (2018), Eq. (1)"),
    ("Plant equipment diesel (L/t mix)", f"{P['loader']:.3f}", "NAPA baseline inventory (Mukherjee, 2021, Table 2)"),
    ("RAP processing to end-of-waste (MJ diesel/t RAP)", f"{P['rap_processing']:.1f}", "NAPA default 0.1 gal/short ton (Mukherjee, 2021)"),
    ("Paving: paver + roller diesel (L/m²)", f"{P['paving']:.4f}", "Italian site data (Giani et al., 2015)"),
    ("Tack coat (kg emulsion/m², bitumen share)", "0.6, 0.55", "Italian site data (Giani et al., 2015)"),
    ("Milling diesel (L/m³)", f"{P['milling']:.2f}", "Italian site data (Giani et al., 2015)"),
    ("CR production diesel (L/t CR); ELT per t CR; ELT collection (km)", "0.83; 1.56; 100", "Case data, Italian ELT system (Puccini et al., 2019)"),
    ("Distances bitumen / PMB / aggregate / CR / additive / to site / to plant (km)", "100 / 110 / 200 / 320 / 340 / 70 / 70", "Case data (Puccini et al., 2019)"),
    ("Combustion factors natural gas / diesel / pet-coke (g CO2/MJ); NCV diesel, bitumen (MJ/kg)", "56.1 / 74.1 / 97.5; 43.0, 40.2", "EU MRR, Annex VI (European Commission, 2018)"),
    ("Natural gas incl. CH4, N2O and upstream (g CO2e/MJ)", f"{ds.EF_NG:.2f}", "MRR combustion; IPCC (2006) CH4/N2O; well-to-tank from Scarlat et al. (2022)"),
    ("Diesel, machinery / trucks (kg CO2e/L)", f"{ds.KG_PER_L_OFF:.3f} / {ds.KG_PER_L_ROAD:.3f}", "As above"),
    ("Electricity, Italian consumption mix (kg CO2e/kWh); primary energy factor", f"{ds.EF_EL}; {ds.PEF_EL}", "Scarlat et al. (2022); European Parliament and Council (2018)"),
    ("Aggregate PENRE (MJ/t)", f"{ds.AGG_PENRE:.1f}", "Mean of EPDs BREG EN EPD 000205 and NEPD-3259-1900"),
    ("SBS PENRT; PENRM (MJ/kg)", f"{ds.SBS_PENRT:.1f}; {ds.SBS_PENRM:.0f}", "Asphalt Institute (Wildnauer et al., 2019), Table 2; PENRM assumed"),
    ("Waste-tyre CO2 factor (g/MJ); biomass fraction", f"{ds.ELT['EF_tyre']}; {ds.ELT['biomass']}", "EU MRR, Annex VI; WBCSD (2011)"),
    ("ELT calorific value (MJ/kg)", f"{ds.ELT['LHV']:.2f}", "Bianco et al. (2021)"),
    ("Mixture density dense/gap; open (kg/m³)", f"{ds.RHO['dense']:.0f}; {ds.RHO['open']:.0f}", "Italian plant data (Giani et al., 2015); derived"),
    ("Market destinations ψa/ψu/ψl: IT; ES; DE", "0.25/0.50/0.25; 0.73/0.24/0.03; 0.87/0.13/0", "EAPA (2023); Dunn et al. (2022); IT remainder split assumed"),
    ("Italian ELT share to energy recovery", f"{ds.S_ELT_AVG}", "Ecopneus data reported by Bianco et al. (2021)"),
]
table("Table S3. Fixed inventory data and background factors.", pd.DataFrame(rows, columns=["Item", "Value", "Source"]),
      widths=[11, 6, 8.5], size=8)

# S4 ---------------------------------------------------------------------------------------------
e = pd.read_csv(D + "epd_nominal.csv")
mods = ["A1", "A2", "A3", "A4", "A5", "C1", "C2", "C3", "C4", "D"]
for mk in ["IT", "ES", "DE"]:
    for g, gl in (("g1", "generation 1"), ("ss", "steady state")):
        x = e[(e.market == mk) & (e.gen == g)].set_index("alt").loc[ALTS]
        rows = []
        for mo in mods:
            rows.append([f"GWP {mo}"] + [f"{v:.2f}" for v in x[f"GWP_{mo}"]])
        rows.append(["GWP A–C"] + [f"{v:.1f}" for v in x[[f"GWP_{m}" for m in mods[:-1]]].sum(axis=1)])
        rows.append(["PENRE A–C (MJ)"] + [f"{v:.0f}" for v in x[[f"PENRE_{m}" for m in mods[:-1]]].sum(axis=1)])
        rows.append(["PENRE D (MJ)"] + [f"{v:.0f}" for v in x["PENRE_D"]])
        rows.append(["ADP-fossil A1–A3 (MJ)"] + [f"{v:.0f}" for v in x[["PENRE_A1", "PENRE_A2", "PENRE_A3"]].sum(axis=1) + x["PENRM_A1"]])
        rows.append(["ADP-fossil A–C (MJ)"] + [f"{v:.0f}" for v in x[[f"PENRE_{m}" for m in mods[:-1]]].sum(axis=1) + x["PENRM_A1"] + x["PENRM_A5"]])
        rows.append(["PENRM A1+A5 (MJ)"] + [f"{v:.0f}" for v in x["PENRM_A1"] + x["PENRM_A5"]])
        rows.append(["PENRM C3 (MJ)"] + [f"{v:.0f}" for v in x["PENRM_C3"]])
        for c, lab in (("SM", "SM (kg)"), ("MFR", "MFR (kg)"), ("NHWD", "NHWD (kg)"), ("bioC", "Biogenic C (kg)"),
                       ("Q_fuel", "Burner fuel (MJ)"), ("virgin_bitumen", "Virgin bitumen (kg)")):
            rows.append([lab] + [f"{v:.2f}" for v in x[c]])
        df = pd.DataFrame(rows, columns=["Indicator (per t)"] + [LAB[a] for a in ALTS])
        table(f"Table S4.{['IT', 'ES', 'DE'].index(mk) * 2 + (1 if g == 'g1' else 2)}. EN 15804+A2 results per tonne of "
              f"mixture, {MK[mk]} market, {gl} (posterior medians; GWP in kg CO2e).", df, widths=[4.2] + [2.6] * 8, size=7)

# S5 ---------------------------------------------------------------------------------------------
s = pd.read_csv(D + "pce_summary.csv")
s["rel_mean_err"] = (s["mean"] - s["mean_quad"]).abs() / s["mean_quad"]
agg = s.groupby(["market", "rule"]).agg(n=("loo", "size"), loo_max=("loo", "max"), q2_min=("q2_val", "min"),
                                        mean_err_max=("rel_mean_err", "max")).reset_index()
agg["rule"] = agg["rule"].map(RULE)
agg = agg.rename(columns={"market": "Market", "rule": "Rule", "n": "Outputs", "loo_max": "Max LOO error",
                          "q2_min": "Min validation Q²", "mean_err_max": "Max |mean error|"})
for c in ["Max LOO error", "Max |mean error|"]:
    agg[c] = agg[c].map(lambda v: f"{v:.2e}")
agg["Min validation Q²"] = agg["Min validation Q²"].map(lambda v: f"{v:.5f}")
table("Table S5. Accuracy of the polynomial chaos surrogates (degree 4, 1475 terms, 19,185 Smolyak nodes; validation on "
      "1035 Gauss–Hermite sparse-grid nodes).", agg, size=8)

# S6 ---------------------------------------------------------------------------------------------
q = pd.read_csv(D + "quantiles.csv")
ss = s[s.gen == "ss"].merge(q, on=["market", "alt", "rule"], how="left")
rows = []
for mk in ["IT", "ES", "DE"]:
    for r in ["cutoff", "CFF0.8", "CFF0.5", "CFF0.2", "0:100", "EN15804D", "conseq", "conseq_noELT"]:
        x = ss[(ss.market == mk) & (ss.rule == r)].set_index("alt")
        if len(x) == 0:
            continue
        rows.append([MK[mk], RULE[r]] + [f"{x.loc[a, 'mean']:.3f} ({x.loc[a, 'q05']:.2f}–{x.loc[a, 'q95']:.2f})"
                                         if not np.isnan(x.loc[a, 'q05']) else f"{x.loc[a, 'mean']:.3f}" for a in ALTS])
table("Table S6. Annualized GWP (kg CO2e m⁻² yr⁻¹; PCE mean and, where computed, inverse-FORM 90 % interval), steady state.",
      pd.DataFrame(rows, columns=["Market", "Rule"] + [LAB[a] for a in ALTS]), widths=[2.4, 2.8] + [2.5] * 8, size=6.5)

# S7 ---------------------------------------------------------------------------------------------
f = pd.read_csv(D + "form_pairs.csv")
f["Pair"] = f["pair"].map(lambda p: " < ".join(LAB[a] for a in p.split("-")))
f["Rule"] = f["rule"].map(RULE)
f["Top inputs (α²)"] = f.apply(lambda r: "; ".join(f"{ds.PARAM_LABEL[r[f'top{i}']]} {r[f'a{i}']:.2f}" for i in (1, 2, 3)
                                                     if isinstance(r[f"top{i}"], str)), axis=1)
out = f[["market", "Pair", "Rule", "beta", "p_form", "p_sorm", "p_moment", "nit", "ok", "Top inputs (α²)"]].copy()
out.columns = ["Market", "Comparison", "Rule", "β", "P FORM", "P SORM", "P normal (PCE moments)", "Iterations", "Converged",
               "Top inputs (α²)"]
out = out.sort_values(["Comparison", "Rule", "Market"])
for c in ["β", "P FORM", "P SORM", "P normal (PCE moments)"]:
    out[c] = out[c].map(lambda v: f"{v:.3f}")
table("Table S7. Probability that the first option has the lower annualized GWP (FORM on the original model, SORM "
      "after Breitung, and the normal approximation from PCE moments). Non-converged cases (G-WR < D-WR) have a "
      "difference that is positive for all admissible inputs.", out, widths=[1.3, 2.6, 2.8, 1.2, 1.3, 1.3, 1.8, 1.4, 1.5, 9.0], size=6.5)

# S8 ---------------------------------------------------------------------------------------------
ev = pd.read_csv(D + "evppi.csv")
ev = ev[ev.evppi > 1e-4].copy()
ev["evppi_g"] = 1000 * ev["evppi"]
rows = []
for (mk, dec, r), g in ev.groupby(["market", "decision", "rule"]):
    g = g.sort_values("evppi_g", ascending=False).head(4)
    rows.append([MK[mk], dec, RULE[r], LAB[g["best"].iloc[0]], "; ".join(f"{ds.PARAM_LABEL[p]} {v:.1f}" for p, v in zip(g.param, g.evppi_g)),
                 f"{1000 * g['group_top4'].iloc[0]:.1f}"])
table("Table S8. Expected value of partial perfect information (g CO2e m⁻² yr⁻¹) of the most valuable inputs, by decision "
      "set, rule and market.", pd.DataFrame(rows, columns=["Market", "Decision set", "Rule", "Best option", "Top inputs (EVPPI)",
                                                            "Top-4 group EVPPI"]), widths=[2.6, 1.8, 3.0, 1.6, 12.5, 2.0], size=7)

# S9 / S10 / S11 ---------------------------------------------------------------------------------------
vv = pd.read_csv(D + "validation.csv")
vv["alt"] = vv["alt"].map(LAB)
vv = vv[["alt", "A13_q05", "A13_med", "A13_q95", "A13_med_local", "A3_q05", "A3_med", "A3_q95"]].round(1)
vv.columns = ["Alternative", "A1–A3 5 %", "A1–A3 median", "A1–A3 95 %", "A1–A3 median, 30-km haul", "A3 5 %", "A3 median", "A3 95 %"]
table("Table S9. Model A1–A3 and A3 GWP per tonne (kg CO2e) used for the external validation (generation 1; inverse FORM quantiles).",
      vv, size=8, note="Reference EPDs: AMPLIA Infrastructures (2024a, 2024b), EPDITALY0617/0618; MPA (2024); Miller et al. (2024), NAPA SIP-108; NCC Industry Nordic (2023a, 2023b), S-P-03642/S-P-03978.")
kf = pd.read_csv(D + "kiln_fuel.csv")
kt = kf.pivot_table(index=["variant", "D_ELT"], columns=["pair", "market"], values="p").round(3).reset_index()
kt.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in kt.columns]
kt["D_ELT"] = kt["D_ELT"].round(3)
table("Table S10. FORM/SORM probability that the first option has the lower annualized GWP under the consequential benchmark, "
      "for alternative marginal kiln fuels (EU MRR default factors).", kt, widths=[4.6, 1.4] + [1.6] * 12, size=6.5)
us = pd.read_csv(D + "us_test.csv")
um = us[us.kind == "mean"].pivot_table(index="alt", columns=["context", "rule"], values="value")
um = (um / um.loc["S"] - 1).mul(100).round(1)
um.index = [LAB[a] for a in um.index]
um.columns = [f"{c} {RULE[r]}" for c, r in um.columns]
table("Table S11. Regional transferability: expected annualized GWP relative to S (%), saturated (IT) and constrained (DE) "
      "European markets and the US context (eGRID 2022 electricity; 2022 US RAP flows).", um.reset_index().rename(columns={"index": "Alternative"}), size=6.5)
up = us[us.kind == "p"].pivot_table(index="alt", columns=["context", "rule"], values="value").round(3)
up.columns = [f"{c} {RULE[r]}" for c, r in up.columns]
table("Table S12. Regional transferability: FORM/SORM probability that the first option has the lower annualized GWP.",
      up.reset_index().rename(columns={"alt": "Comparison"}), size=6.5)

# S13-S16: ADP-fossil -------------------------------------------------------------------------------
asum = pd.read_csv(D + "adpf_pce_summary.csv")
aa = asum[asum.gen == "ss"]
rows = []
for mk in ["IT", "ES", "DE"]:
    t = aa[aa.market == mk].pivot(index="alt", columns="rule", values="mean")
    for j in ALTS:
        r_ = [MK[mk], LAB[j]]
        for rl in ["cutoff", "CFF0.8", "CFF0.5", "CFF0.2", "0:100", "EN15804D", "conseq_noELT", "conseq"]:
            v, vs = t.loc[j, rl], t.loc["S", rl]
            r_.append(f"{v:.1f}" if j == "S" else f"{v:.1f} ({100 * (v / vs - 1):+.0f} %)")
        rows.append(r_)
table("Table S13. Expected annualized ADP-fossil (MJ m⁻² yr⁻¹; PCE mean, steady state) and change relative to S under the "
      "same rule, for all rules and markets.",
      pd.DataFrame(rows, columns=["Market", "Alternative"] + [RULE[r] for r in ["cutoff", "CFF0.8", "CFF0.5", "CFF0.2", "0:100",
                                                                                 "EN15804D", "conseq_noELT", "conseq"]]),
      widths=[2.4, 1.6] + [2.1] * 8, size=6.5,
      note=f"Surrogate accuracy for the {len(asum)} ADP-fossil outputs: largest leave-one-out error {asum.loo.max():.1e}; "
           f"smallest validation Q² {asum.q2_val.min():.4f}. Consequential results include Δ_ELT,F = 32.45 MJ kg⁻¹ CR (s_ELT = 1).")
aq = pd.read_csv(D + "adpf_quantiles.csv")
aq["alt"] = aq["alt"].map(LAB)
aq["rule"] = aq["rule"].map(RULE)
aq["market"] = aq["market"].map(MK)
aq = aq.round(1)
aq.columns = ["Market", "Alternative", "Rule", "5 %", "Median", "95 %"]
table("Table S14. Inverse-FORM 5 %, 50 % and 95 % quantiles of annualized ADP-fossil (MJ m⁻² yr⁻¹).", aq,
      widths=[3, 2, 3.5, 1.5, 1.5, 1.5], size=7)
fj = pd.read_csv(D + "adpf_form_joint.csv")
capF = fj["beta_adpf"].abs() >= 8.5 - 1e-9
fj = fj[["market", "pair", "rule", "p_gwp", "p_adpf", "rho", "p_both", "p_tradeoff", "top1", "a1"]].copy()
fj.loc[capF, ["top1", "a1"]] = np.nan
fj["market"] = fj["market"].map(MK)
fj["rule"] = fj["rule"].map(RULE)
fj["pair"] = fj["pair"].map(lambda x: " < ".join(LAB[k] for k in x.split("-")))
pfmt = lambda v: ("<0.001" if v < 0.0005 else (">0.999" if v > 0.9995 else f"{v:.3f}"))
for c in ["p_gwp", "p_adpf", "p_both", "p_tradeoff"]:
    fj[c] = fj[c].map(pfmt)
for c in ["rho", "a1"]:
    fj[c] = fj[c].round(3)
fj["top1"] = fj["top1"].map(lambda k: ds.PARAM_LABEL.get(k, k) if isinstance(k, str) else "– (β > 8.5)")
fj.columns = ["Market", "Comparison", "Rule", "P (GWP)", "P (ADP-fossil)", "ρ_GF", "P (both)", "P (trade-off)",
              "Main input, ADP-fossil", "α²"]
table("Table S15. FORM/SORM probability that the first option has the lower annualized impact, for GWP-total and ADP-fossil, "
      "correlation of the two linearized limit states, first-order system estimate of the probability of being better on "
      "both indicators, and probability of a trade-off.", fj,
      note="For G-WR < D-WR the ADP-fossil reliability index exceeds the cap of 8.5 under every rule; correlation and "
           "importance factors are not reported for these cases.", widths=[2.6, 2.4, 3.2, 1.3, 1.5, 1.0, 1.3, 1.5, 3.6, 1.0],
      size=6.2)
bb = pd.read_csv(D + "adpf_binder_bank.csv")
bg = pd.read_csv(D + "binder_bank.csv")
bb = bb.merge(bg[["market", "rule", "ratio"]].rename(columns={"ratio": "ratio_gwp"}), on=["market", "rule"])
bb["market"] = bb["market"].map(MK)
bb["rule"] = bb["rule"].map(RULE)
bb = bb[["market", "rule", "extra_binder_burden", "refund", "ratio", "ratio_gwp"]]
bb["ratio"] = (100 * bb["ratio"]).round(1)
bb["ratio_gwp"] = (100 * bb["ratio_gwp"]).round(1)
bb["extra_binder_burden"] = bb["extra_binder_burden"].round(2)
bb["refund"] = bb["refund"].round(2)
bb.columns = ["Market", "Rule", "Extra binder burden (MJ m⁻² yr⁻¹)", "Refund (MJ m⁻² yr⁻¹)", "Refund, ADP-fossil (%)",
              "Refund, GWP (%)"]
table("Table S16. Binder bank in ADP-fossil terms: extra virgin-binder burden of G-WR relative to D-WR (process and feedstock "
      "energy) and share refunded at end of life, with the GWP share for comparison.", bb, widths=[3, 3.6, 3, 2.6, 2.4, 2.2],
      size=7)
ev = pd.read_csv(D + "adpf_evppi.csv")
rows = []
for (mk, dec, r), g in ev.groupby(["market", "decision", "rule"], sort=False):
    g = g.sort_values("evppi", ascending=False).head(4)
    rows.append([MK[mk], dec, RULE[r], LAB[g["best"].iloc[0]],
                 "; ".join(f"{ds.PARAM_LABEL[p]} {v:.2f}" for p, v in zip(g.param, g.evppi))])
table("Table S17. EVPPI (MJ m⁻² yr⁻¹) of the four most valuable inputs for the ADP-fossil decision, by decision set, rule "
      "and market.", pd.DataFrame(rows, columns=["Market", "Decision set", "Rule", "Best option", "Top inputs (EVPPI)"]),
      widths=[2.6, 1.8, 3.0, 1.6, 14.5], size=7)

zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None and zoom.get(qn("w:percent")) is None:
    zoom.set(qn("w:percent"), "100")
doc.save(OUT + "Supplementary_material.docx")

# Excel workbook ----------------------------------------------------------------------------------
with pd.ExcelWriter(OUT + "Supplementary_data.xlsx") as xw:
    readme = pd.DataFrame({"Sheet": ["bayes_table", "epd_nominal", "pce_summary", "quantiles", "form_pairs", "sobol_outputs",
                                     "sobol_differences", "evppi", "regret", "binder_bank", "trajectories", "validation",
                                     "kiln_fuel", "us_test", "adpf_nominal", "adpf_pce_summary", "adpf_quantiles",
                                     "adpf_form_joint", "adpf_sobol_differences", "adpf_evppi", "adpf_binder_bank"],
                           "Content": ["Published data, sources and calibrated distributions of the 22 inputs",
                                       "EN 15804+A2 module results per t at posterior medians (all markets, gen 1 and steady state)",
                                       "PCE mean, SD, LOO error, validation Q² and quadrature check for every output",
                                       "Inverse-FORM 5 %, 50 % and 95 % quantiles of annualized GWP",
                                       "FORM/SORM rank-reversal probabilities and importance factors",
                                       "First-order and total Sobol indices of each output",
                                       "First-order and total Sobol indices of pairwise differences",
                                       "EVPPI by input, decision set, rule and market (kg CO2e m-2 yr-1)",
                                       "Regret of attributional choices against the consequential benchmark",
                                       "Binder-bank refund of G-WR relative to D-WR",
                                       "Multi-generation trajectories (posterior medians)",
                                       "A1-A3 and A3 GWP per tonne for external validation",
                                       "Kiln marginal-fuel sensitivity of the consequential comparisons",
                                       "US transferability test: means and probabilities",
                                       "ADP-fossil per t (A1-A3, A-C, D) and annualized at posterior medians",
                                       "ADP-fossil PCE mean, SD, LOO error and validation Q² for every output",
                                       "Inverse-FORM quantiles of annualized ADP-fossil",
                                       "FORM/SORM probabilities for GWP and ADP-fossil, joint and trade-off probabilities",
                                       "Sobol indices of pairwise ADP-fossil differences",
                                       "EVPPI for the ADP-fossil decision (MJ m-2 yr-1)",
                                       "Binder-bank refund of G-WR relative to D-WR in ADP-fossil terms"]})
    readme.to_excel(xw, sheet_name="README", index=False)
    for name in readme.Sheet:
        pd.read_csv(D + name + ".csv").to_excel(xw, sheet_name=name[:31], index=False)
print("supplementary done")
