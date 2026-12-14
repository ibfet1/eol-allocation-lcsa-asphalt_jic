"""
Multi-generation, EN 15804+A2-structured LCA model of asphalt wearing courses.

For each alternative j and generation g = 1..G the recipe is updated by a binder mass balance:
the virgin binder demand falls by the binder that RAP actually activates, RAP is drawn from the market
(generation 1) or from the road's own millings (g >= 2, share omega), and the binder/rubber content of the
millings that leave each generation is tracked. Inventories are organised in modules A1-A5, C1-C4 and D.
End-of-life allocation rules and a consequential benchmark are then applied per generation.

All functions are vectorised over parameter arrays of length N.
"""
import numpy as np
from data_sources import (ALTS, ALT_IDS, BASE, L_PAVEMENT, C_AR, X_SBS, RHO, PROC, DIST, EF_NG, KG_PER_L_OFF,
                          KG_PER_L_ROAD, MJ_PER_L_DIESEL, EF_EL, PEF_EL, PENRM_BIT, SBS_PENRT, SBS_PENRM,
                          AGG_PENRE, MARKETS, ELT)

G_GEN = 10
RULES = ["cutoff", "EN15804D", "0:100", "CFF0.5", "CFF0.2", "CFF0.8", "conseq"]
RULE_LABEL = {"cutoff": "Cut-off (A-C)", "EN15804D": "EN 15804 (A-C + D)", "0:100": "End-of-life (0:100)",
              "CFF0.5": "CFF, A = 0.5", "CFF0.2": "CFF, A = 0.2", "CFF0.8": "CFF, A = 0.8",
              "conseq": "Consequential"}
MODULES = ["A1", "A2", "A3", "A4", "A5", "C1", "C2", "C3", "C4"]


def _water_energy(T):
    """kJ per kg of water heated from T0, evaporated and superheated to T (Chen & Wang 2018, Eq. 1)."""
    p = PROC
    return p["c_w"] * (100.0 - p["T0"]) + p["Lv"] + p["c_steam"] * (T - 100.0)


def theoretical_heat_ref(P):
    """kJ per kg (= MJ per t) of heat needed by the virgin reference hot mix S at its production temperature."""
    a = ALTS["S"]
    T = PROC["T_HMA"]["neat"]
    agg, bnd = a["agg"] / 1000.0, a["bnd"] / 1000.0
    return (agg * PROC["c_agg"] + bnd * PROC["c_bin"]) * (T - PROC["T0"]) + P["w_v"] * agg * _water_energy(T)


def eta_eff(P):
    """Effective plant thermal efficiency implied by the inventory burner fuel of a conventional hot mix."""
    return theoretical_heat_ref(P) / P["F_ref"]


def unit_credit(beta, rub, doa, P, T_recv=165.0):
    """GWP and PENRE (per kg RAP) of virgin materials displaced by 1 kg RAP in a generic (neat-binder) mix,
    net of the extra drying energy caused by the RAP/aggregate moisture difference."""
    dry_MJ = np.maximum(P["w_R"] - P["w_v"], 0.0) * _water_energy(T_recv) / P["eta"] / 1000.0
    g = doa * beta * P["GWP_bit"] + (1.0 - beta - rub) * P["GWP_agg"] / 1000.0 - dry_MJ * EF_NG / 1000.0
    e = doa * beta * P["PENRE_bit"] + (1.0 - beta - rub) * AGG_PENRE / 1000.0 - dry_MJ
    m = doa * beta * PENRM_BIT          # avoided feedstock (only used outside EN 15804 logic)
    return g, e, m


def gwp_CR(P):
    """kg CO2e per kg crumb rubber (cut-off: grinding electricity, diesel, ELT collection)."""
    return (P["E_CR"] / 1000.0 * EF_EL + PROC["CR_diesel"] / 1000.0 * KG_PER_L_OFF
            + PROC["CR_ELT_per_t"] * PROC["CR_collect_km"] / 1000.0 * P["f_tr"] * KG_PER_L_ROAD)


def penre_CR(P):
    return (P["E_CR"] / 1000.0 * 3.6 * PEF_EL + PROC["CR_diesel"] / 1000.0 * MJ_PER_L_DIESEL
            + PROC["CR_ELT_per_t"] * PROC["CR_collect_km"] / 1000.0 * P["f_tr"] * MJ_PER_L_DIESEL)


def is_rubberized(a):
    return a["binder"] in ("AR",) or a.get("crd", 0) > 0 or a["binder"] == "PMB"


def generation_inventory(a, rec, P, mk, rho, h):
    """Module inventories per kg of mix for one generation (dict of arrays)."""
    N = P["GWP_bit"].shape[0]
    out = {}
    bit, sbs, crw, crd, add, r, agg, bnd = rec["bit"], rec["sbs"], rec["crw"], rec["crd"], rec["add"], rec["r"], rec["agg"], rec["bnd"]
    # ---- A1 raw materials
    gCR = gwp_CR(P)
    out["A1"] = bit * P["GWP_bit"] + sbs * P["GWP_SBS"] + (crw + crd) * gCR + agg * P["GWP_agg"] / 1000.0
    out["A1_E"] = (bit * P["PENRE_bit"] + sbs * (SBS_PENRT - SBS_PENRM) + (crw + crd) * penre_CR(P)
                   + agg * AGG_PENRE / 1000.0)
    out["A1_M"] = bit * PENRM_BIT + sbs * SBS_PENRM
    out["SM"] = r + crw + crd + 0 * bit
    # ---- A2 transport to plant
    if a["binder"] == "PMB":
        tkm = (bit + sbs) * DIST["PMB"]
    else:
        tkm = bit * DIST["bitumen"]
    tkm = (tkm + agg * DIST["agg"] + (crw + crd) * DIST["CR"] + add * DIST["add"]) / 1000.0
    fuel = tkm * P["f_tr"]
    out["A2"], out["A2_E"] = fuel * KG_PER_L_ROAD, fuel * MJ_PER_L_DIESEL
    # ---- A3 plant: thermodynamic heating (Chen & Wang 2018) / efficiency, electricity, loader
    T = PROC["T_HMA"][a["binder"]] - (P["dT_W"] if a["wma"] else 0.0)
    dT = T - PROC["T0"]
    beta_in = rec["beta_in"]
    q_sens = (agg * PROC["c_agg"] + r * ((1 - beta_in) * PROC["c_agg"] + beta_in * PROC["c_bin"])
              + (bnd + crd) * PROC["c_bin"]) * dT
    m_w = P["w_v"] * agg + P["w_R"] * r
    q_w = m_w * _water_energy(T)
    q_ar = (1 - C_AR) * bnd * PROC["c_bin"] * PROC["AR_superheat"] if a["binder"] == "AR" else 0.0
    Q = (q_sens + q_w + q_ar) / P["eta"] / 1000.0            # MJ fuel per kg mix
    elec = P["E_el"] / 1000.0 + (bnd * PROC["E_AR_blend"] / 1000.0 if a["binder"] == "AR" else 0.0)
    loader = PROC["loader"] / 1000.0
    out["A3"] = Q * EF_NG / 1000.0 + elec * EF_EL + loader * KG_PER_L_OFF
    out["A3_E"] = Q + elec * 3.6 * PEF_EL + loader * MJ_PER_L_DIESEL
    out["Q_fuel"] = Q
    # ---- A4 transport to site
    f4 = DIST["to_site"] / 1000.0 * P["f_tr"]
    out["A4"], out["A4_E"] = f4 * KG_PER_L_ROAD, f4 * MJ_PER_L_DIESEL
    # ---- A5 paving + tack coat (per m2 -> per kg)
    M = rho * h
    tack_b = PROC["tack_emulsion"] * PROC["tack_bitumen_share"]
    tack_tr = PROC["tack_emulsion"] * DIST["emulsion"] / 1000.0 * P["f_tr"]
    out["A5"] = (PROC["paving"] * KG_PER_L_OFF + tack_b * P["GWP_bit"] + tack_tr * KG_PER_L_ROAD) / M
    out["A5_E"] = (PROC["paving"] * MJ_PER_L_DIESEL + tack_b * P["PENRE_bit"] + tack_tr * MJ_PER_L_DIESEL) / M
    out["A5_M"] = tack_b * PENRM_BIT / M
    # ---- end of life, destinations
    rub = is_rubberized(a)
    psi_a = mk["psi_a"] * (P["kap_psi"] if rub else 1.0)
    psi_u = mk["psi_u"] + mk["psi_a"] * ((1 - P["kap_psi"]) if rub else 0.0)
    psi_l = mk["psi_l"] + 0 * psi_a
    rec_share = psi_a + psi_u
    out["C1"] = PROC["milling"] / rho * KG_PER_L_OFF + 0 * psi_a
    out["C1_E"] = PROC["milling"] / rho * MJ_PER_L_DIESEL + 0 * psi_a
    f2 = DIST["to_plant"] / 1000.0 * P["f_tr"]
    out["C2"], out["C2_E"] = f2 * KG_PER_L_ROAD, f2 * MJ_PER_L_DIESEL
    proc_MJ = rec_share * PROC["rap_processing"] / 1000.0
    out["C3"] = proc_MJ / MJ_PER_L_DIESEL * KG_PER_L_OFF
    out["C3_E"] = proc_MJ
    out["C3_M"] = -rec_share * (out["A1_M"] + out["A5_M"])      # EN 15804+A2 balancing of material-inherent energy
    out["C4"] = psi_l * PROC["landfill_loader"] / 1000.0 * KG_PER_L_OFF
    out["C4_E"] = psi_l * PROC["landfill_loader"] / 1000.0 * MJ_PER_L_DIESEL
    out["MFR"], out["NHWD"] = rec_share, psi_l
    out["psi_a"], out["psi_u"], out["psi_l"] = psi_a, psi_u, psi_l
    out["bioC"] = (crw + crd) * ELT["C_content"] * ELT["biogenic_share"]
    # ---- quality of the outgoing millings and of the RAP input
    doa_out = P["DoA_c"] * (P["kap_R"] if rub else 1.0)
    out["U_out"], out["U_out_E"], out["U_out_M"] = unit_credit(rec["beta"], rec["rub"], doa_out, P)
    out["U_in"], out["U_in_E"], out["U_in_M"] = unit_credit(rec["beta_in"], rec["rub_in"], rec["doa_in"], P)
    out["U_u"] = P["GWP_agg"] / 1000.0
    out["U_u_E"] = AGG_PENRE / 1000.0 + 0 * P["GWP_agg"]
    out["s_eff"] = mk["s"] * (P["kap_psi"] if rub else 1.0)
    return out


def recipes(a, P, G=G_GEN):
    """Binder/rubber mass balance across generations. Returns list of recipe dicts (per kg mix)."""
    N = P["GWP_bit"].shape[0]
    one = np.ones(N)
    r, crd, add = a["rap"] / 1000.0, a["crd"] / 1000.0, a["add"] / 1000.0
    bnd1 = a["bnd"] / 1000.0
    vb1 = bnd1 * (1 - C_AR) if a["binder"] == "AR" else bnd1        # binder-equivalent (rubber excluded)
    rub = is_rubberized(a)
    omega = P["omega_R"] if rub else one
    doa_own = P["DoA_c"] * (P["kap_R"] if rub else 1.0)
    e1 = r * P["DoA_c"] * P["b_c"]
    out = []
    beta_prev, rub_prev = None, None
    for g in range(1, G + 1):
        if g == 1 or r == 0:
            w = 0.0 * one
            beta_in = P["b_c"] * one
            rub_in = 0.0 * one
            doa_in = P["DoA_c"] * one
            e = e1
        else:
            w = omega
            beta_in = w * beta_prev + (1 - w) * P["b_c"]
            rub_in = w * rub_prev
            # activity-weighted binder contribution of the RAP blend
            e = r * (w * doa_own * beta_prev + (1 - w) * P["DoA_c"] * P["b_c"])
            doa_in = np.where(beta_in > 0, e / np.maximum(r * beta_in, 1e-12), 0.0)
        vb = np.maximum(vb1 + e1 - e, 0.2 * vb1)
        if a["binder"] == "AR":
            bnd = vb / (1 - C_AR); crw = C_AR * bnd; bit = vb; sbs = 0 * vb
        elif a["binder"] == "PMB":
            bnd = vb; crw = 0 * vb; bit = (1 - X_SBS) * vb; sbs = X_SBS * vb
        else:
            bnd = vb; crw = 0 * vb; bit = vb; sbs = 0 * vb
        agg = 1.0 - bnd - r - crd - add
        beta = vb + r * beta_in                     # binder-equivalent content of this generation's millings
        rubc = crw + crd + r * rub_in
        out.append(dict(g=g, bit=bit, sbs=sbs, crw=crw, crd=crd * one, add=add * one, r=r, agg=agg, bnd=bnd,
                        beta=beta, rub=rubc, beta_in=beta_in, rub_in=rub_in, doa_in=doa_in, omega=w))
        beta_prev, rub_prev = beta, rubc
    return out


def apply_rules(inv, rec, P, s_elt):
    """Per-kg results (GWP, PENRT) under each end-of-life rule for one generation."""
    AC = sum(inv[m] for m in MODULES)
    AC_E = sum(inv[m + "_E"] for m in MODULES)
    AC_M = inv["A1_M"] + inv["A5_M"] + inv["C3_M"]
    r = rec["r"]
    pa, pu = inv["psi_a"], inv["psi_u"]
    Uo, Ui, Uu = inv["U_out"], inv["U_in"], inv["U_u"]
    UoE, UiE, UuE = inv["U_out_E"], inv["U_in_E"], inv["U_u_E"]
    UoM, UiM = inv["U_out_M"], inv["U_in_M"]
    res = {}
    # EN 15804+A2 Module D (net output flow of the asphalt-route secondary material + unbound route)
    net_a = pa - r
    D = -net_a * Uo - pu * Uu
    D_E = -net_a * UoE - pu * UuE
    res["D"], res["D_E"] = D, D_E
    sub_in, sub_out = r * Ui, pa * Uo + pu * Uu
    sub_in_E, sub_out_E = r * (UiE + UiM), pa * (UoE + UoM) + pu * UuE
    res["cutoff"], res["cutoff_E"] = AC, AC_E + AC_M
    res["EN15804D"], res["EN15804D_E"] = AC + D, AC_E + AC_M + D_E
    # outside EN 15804: avoided feedstock counted; material-inherent energy not balanced at C3
    AC_E_noC3 = AC_E + inv["A1_M"] + inv["A5_M"]
    res["0:100"], res["0:100_E"] = AC + sub_in - sub_out, AC_E_noC3 + sub_in_E - sub_out_E
    for A in (0.5, 0.2, 0.8):
        k = f"CFF{A}"
        res[k] = AC + (1 - A) * (sub_in - sub_out)
        res[k + "_E"] = AC_E_noC3 + (1 - A) * (sub_in_E - sub_out_E)
    # consequential benchmark: substitution rate s (RAP market), ELT diverted from cement kilns
    s, se = rec["s_mk"], inv["s_eff"]
    E_out = pa + pu
    cons_in = r * (s * Ui + (1 - s) * Uu)
    cons_out = E_out * (se * Uo + (1 - se) * Uu)
    elt = s_elt * P["D_ELT"] * (rec["crw"] + rec["crd"])
    res["conseq"] = AC + cons_in - cons_out + elt
    res["conseq_noELT"] = AC + cons_in - cons_out
    res["conseq_E"] = (AC_E_noC3 + r * (s * (UiE + UiM) + (1 - s) * UuE)
                       - E_out * (se * (UoE + UoM) + (1 - se) * UuE))
    # ---- ADP-fossil (EN 15804+A2 impact indicator, MJ NCV). Fossil resources extracted for the bitumen and SBS
    # feedstock are counted in A1/A5 and are NOT balanced at C3 (balancing applies only to the PENRM inventory
    # indicator); the Module D and substitution credits therefore include the avoided feedstock.
    D_F = -net_a * (UoE + UoM) - pu * UuE
    res["D_F"] = D_F
    res["cutoff_F"] = AC_E_noC3
    res["EN15804D_F"] = AC_E_noC3 + D_F
    res["0:100_F"] = res["0:100_E"]
    for A in (0.5, 0.2, 0.8):
        res[f"CFF{A}_F"] = res[f"CFF{A}_E"]
    res["conseq_noELT_F"] = res["conseq_E"]
    # tyres diverted from cement kilns are replaced, at equal heat input, by the marginal fossil kiln fuel
    res["conseq_F"] = res["conseq_E"] + s_elt * ELT["LHV"] * ELT.get("fossil_replacement", 1.0) * (rec["crw"] + rec["crd"])
    res["AC"] = AC
    return res


def base_course_rule(P, mk, s_elt, rule):
    """Per-kg result of the base-course mix (structural compensation term)."""
    a = dict(BASE, h=0.11)
    rec = recipes(a, P, G=1)[0]
    rec["s_mk"] = mk["s"]
    inv = generation_inventory(a, rec, P, mk, RHO["dense"], 0.11)
    return apply_rules(inv, rec, P, s_elt)[rule]


def evaluate(P, market="IT", s_elt=1.0, G=G_GEN, keep_modules=False):
    """Main entry. Returns nested dict res[alt] with annualised results per rule (kg CO2e / m2 / yr) for the
    steady state (generation G) and for generation 1, plus module inventories if requested."""
    if "F_ref" in P:
        P = dict(P)
        P["eta"] = eta_eff(P)
    mk = MARKETS[market] if isinstance(market, str) else market
    out = {}
    base_cache = {}
    for j in ALT_IDS:
        a = ALTS[j]
        rho = RHO[a["grad"]]
        M = rho * a["h"]
        recs = recipes(a, P, G)
        L = P["L_dense"] * (P["g_open"] if a["grad"] == "open" else 1.0)
        if a["rap"] > 0:
            L = L * P["lam_RAP"]
        if a["binder"] == "AR":
            L = L * P["lam_wet"]
        elif a["binder"] == "PMB":
            L = L * P["lam_dry"]
        gens = []
        N = P["GWP_bit"].shape[0]
        for rec in recs:
            rec["s_mk"] = mk["s"]
            inv = generation_inventory(a, rec, P, mk, rho, a["h"])
            inv = {k: np.broadcast_to(np.asarray(v, float), (N,)).copy() for k, v in inv.items()}
            res = apply_rules(inv, rec, P, s_elt)
            gens.append((rec, inv, res))
        oj = {"L": L, "M": M}
        for rule in RULES + ["conseq_noELT"]:
            for tag, (rec, inv, res) in (("ss", gens[-1]), ("g1", gens[0])):
                y = M * res[rule] / L
                if a["dbase"] > 0:
                    key = rule
                    if key not in base_cache:
                        base_cache[key] = base_course_rule(P, mk, s_elt, rule)
                    y = y + RHO["dense"] * a["dbase"] * base_cache[key] / L_PAVEMENT[a["grad"]]
                oj[f"{rule}|{tag}"] = y
            if rule + "_E" in gens[-1][2]:
                rec, inv, res = gens[-1]
                oj[f"{rule}_E|ss"] = M * res[rule + "_E"] / L
            # ADP-fossil, annualised (MJ m-2 yr-1), with the same structural base-course compensation as GWP
            for tag, (rec, inv, res) in (("ss", gens[-1]), ("g1", gens[0])):
                y = M * res[rule + "_F"] / L
                if a["dbase"] > 0:
                    key = rule + "_F"
                    if key not in base_cache:
                        base_cache[key] = base_course_rule(P, mk, s_elt, key)
                    y = y + RHO["dense"] * a["dbase"] * base_cache[key] / L_PAVEMENT[a["grad"]]
                oj[f"{rule}_F|{tag}"] = y
        if keep_modules:
            oj["gens"] = gens
        out[j] = oj
    return out


if __name__ == "__main__":
    from bayes import nominal
    P0 = {k: np.array([v]) for k, v in nominal().items()}
    for mkt in ["IT", "ES", "DE"]:
        res = evaluate(P0, mkt, keep_modules=True)
        print(f"\n=== market {mkt}: annualised GWP, kg CO2e/m2/yr (steady state) ===")
        print("alt    L   " + "  ".join(f"{r:>9s}" for r in RULES))
        for j in ALT_IDS:
            print(f"{j:4s} {res[j]['L'][0]:4.1f} " + "  ".join(f"{res[j][r + '|ss'][0]:9.3f}" for r in RULES))
    # per-tonne EPD, generation 1, IT
    res = evaluate(P0, "IT", keep_modules=True)
    print("\nPer tonne gen-1 IT (A1..C4, D, Q_fuel MJ/t):")
    for j in ALT_IDS:
        rec, inv, rr = res[j]["gens"][0]
        print(j, " ".join(f"{m}={1000 * inv[m][0]:6.2f}" for m in MODULES), f"D={1000 * rr['D'][0]:6.2f}",
              f"Q={1000 * inv['Q_fuel'][0]:5.0f}", f"beta={rec['beta'][0]:.4f}")
