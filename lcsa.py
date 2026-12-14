"""
Life cycle sustainability assessment (LCSA) extension of the multi-generation model.

Economic pillar - environmental life cycle costing (LCC) of the road agency (Swarr et al., 2011): bottom-up from the
same mass balance (recipes, plant fuel and electricity) as the LCA, priced with the ANAS 2024 national price list and
Eurostat energy prices. The non-material cost of a laid mixture (plant, haulage, laying, compaction, overheads) is
calibrated so that the reference mixture reproduces the ANAS item price (dense and gap: D.01.021.a; open: D.01.036.a);
material and energy costs are marked up by the 15 % general expenses and 10 % profit that ANAS applies. Millings are
ceded at the ANAS price of milled material, so market prices, not an allocation rule, share the value of RAP between
cycles. Cash flows are annualised as an equivalent annual cost (EAC) at the 4 % real EU financial discount rate.
A system-cost variant adds the cost of the coal that cement kilns buy to replace the diverted tyres (s_ELT), the
monetary counterpart of the ELT term of Eq. 7.

Social pillar - health and safety of workers (UNEP, 2020): on-site labour hours per m2 and year from the labour
content of the ANAS items divided by the hourly labour cost, converted to expected occupational accidents with the
Eurostat incidence rates of the construction sector.

All functions are vectorised; germs: 22 LCA inputs followed by the price/labour inputs of lcsa_data.PRICE_ORDER.
"""
import numpy as np
from data_sources import ALTS, ALT_IDS, BASE, RHO, L_PAVEMENT, PROC, MARKETS, ELT
from model import evaluate, recipes, generation_inventory, eta_eff
from bayes import transform as transform_lca
from data_sources import PARAM_ORDER
from lcsa_data import (PRICES, PRICE_ORDER, SG_UI, P_WEAR, P_DRAIN, VALID, LAB, ACC_NONFATAL, ACC_FATAL)
from scipy import stats

D_LCA = len(PARAM_ORDER)
D_P = len(PRICE_ORDER)
D_ALL = D_LCA + D_P


def transform_prices(XI):
    """XI (D_P, n) standard normal -> dict of price arrays (lognormal, median = official value; discount normal)."""
    out = {}
    z = stats.norm.ppf(0.95)
    for i, k in enumerate(PRICE_ORDER):
        med, q05, q95 = PRICES[k][:3]
        if k == "disc":
            out[k] = med + (q95 - q05) / (2 * z) * XI[i]
        else:
            sig = np.log(q95 / q05) / (2 * z)
            out[k] = np.exp(np.log(med) + sig * XI[i])
    return out


def nominal_prices():
    return {k: v[0] for k, v in transform_prices(np.zeros((D_P, 1))).items()}


def direct_cost(a, rec, inv, P, pr):
    """Material and energy cost (EUR) per kg of mixture, direct costs before mark-up."""
    if a["binder"] == "AR":
        c_bnd = rec["bnd"] * pr["p_AR"]
    elif a["binder"] == "PMB":
        c_bnd = rec["bnd"] * pr["p_PMB"]
    else:
        c_bnd = rec["bit"] * pr["p_bit"]
    elec = P["E_el"] / 1000.0 + (rec["bnd"] * PROC["E_AR_blend"] / 1000.0 if a["binder"] == "AR" else 0.0)
    return (c_bnd + rec["crd"] * pr["p_CR"] + rec["add"] * pr["p_add"] + rec["agg"] * pr["p_agg"] / 1000.0
            + rec["r"] * pr["p_RAPm"] / 1000.0 + inv["Q_fuel"] * pr["p_gas"] + elec * pr["p_el"])


def _mix(a, P, G=1, mk="IT"):
    """recipe and inventory of generation G (vectorised) for a recipe dict a."""
    mkd = MARKETS[mk] if isinstance(mk, str) else mk
    rec = recipes(a, P, G)[-1]
    inv = generation_inventory(a, rec, P, mkd, RHO[a["grad"]], a["h"])
    return rec, inv


# reference mixtures for the calibration of the non-material cost
REF_DENSE = dict(ALTS["S"])
REF_OPEN = dict(ALTS["ODR"], label="virgin porous PMB", rap=0.0, crd=0.0, add=0.0, wma=False, dbase=0.0)
REF_OPEN["agg"] = 1000.0 - REF_OPEN["bnd"]


def virgin(j, binder=None):
    """virgin (no RAP, no WMA) version of mixture j, for validation against ANAS rubber items."""
    a = dict(ALTS[j], rap=0.0, add=0.0, wma=False, dbase=0.0)
    if binder:
        a["binder"] = binder
    a["agg"] = 1000.0 - a["bnd"] - a["crd"]
    return a


def residuals(P, pr):
    """Calibrated non-material cost (EUR/m3) at nominal prices, scaled by k_res."""
    if "F_ref" in P:
        P = dict(P); P["eta"] = eta_eff(P)
    out = {}
    for tag, a, price in (("dense", REF_DENSE, P_WEAR), ("open", REF_OPEN, P_DRAIN)):
        rec, inv = _mix(a, P)
        out[tag] = price - SG_UI * RHO[a["grad"]] * direct_cost(a, rec, inv, P, pr)
    return out


_P0 = None


def nominal_residuals():
    """non-material cost at posterior-median LCA inputs and official prices (deterministic calibration)."""
    global _P0
    from bayes import nominal
    if _P0 is None:
        P = {k: np.array([v]) for k, v in nominal().items()}
        pr = {k: np.array([v]) for k, v in nominal_prices().items()}
        _P0 = {k: float(v[0]) for k, v in residuals(P, pr).items()}
    return _P0


def mix_price(a, rec, inv, P, pr):
    """EUR per m3 of compacted mixture, supplied and laid (ANAS basis)."""
    R0 = nominal_residuals()
    R = (R0["open"] if a["grad"] == "open" else R0["dense"]) * pr["k_res"]
    return R + SG_UI * RHO[a["grad"]] * direct_cost(a, rec, inv, P, pr)


S_ANCHOR = 0.25          # substitution rate of the market whose official price of millings is used (Italy)
RAP_PRICE_MODE = "market"   # "market": price follows s; "official": Italian price in every market (sensitivity)


def replacement_value(P, pr):
    """EUR per t of RAP: direct cost of the virgin binder and aggregate that 1 t of conventional RAP replaces
    (the monetary analogue of U in Eq. 4, without the drying term)."""
    return 1000.0 * (P["DoA_c"] * P["b_c"] * pr["p_bit"] + (1.0 - P["b_c"]) * pr["p_agg"] / 1000.0)


def rap_price(s, P, pr, mode="market"):
    """Market-consistent price of millings (EUR/t): the official ANAS price in the saturated (Italian) market,
    rising linearly with the substitution rate to the replacement value at s = 1, the full-displacement assumption of
    module D; floored at the official price below s = 0.25."""
    p0 = pr["p_RAPm"]
    if mode == "official":
        return p0
    w = max(float(s) - S_ANCHOR, 0.0) / (1.0 - S_ANCHOR)
    return p0 + w * (replacement_value(P, pr) - p0)


def crf(r, L):
    return np.where(np.abs(r) < 1e-9, 1.0 / L, r / (1.0 - (1.0 + r) ** (-L)))


def lcsa_eval(U, market="IT", s_elt=1.0, return_parts=False):
    """U: (D_ALL, n). Returns dict per alternative with LCA outputs (as model.evaluate) and
    EAC (EUR m-2 yr-1, agency), EACsys (with kiln replacement fuel), LCC0 (undiscounted), hours (h m-2 yr-1)."""
    return lcsa_from_P(transform_lca(U[:D_LCA]), transform_prices(U[D_LCA:]), market, s_elt, return_parts)


def lcsa_from_P(P, pr, market="IT", s_elt=1.0, return_parts=False):
    """Same as lcsa_eval for physical inputs P (LCA) and pr (prices)."""
    res = evaluate(P, market, s_elt=s_elt, keep_modules=True)
    if "F_ref" in P:
        P = dict(P); P["eta"] = eta_eff(P)
    mk = MARKETS[market] if isinstance(market, str) else market
    pr = dict(pr)
    pr["p_RAPm"] = rap_price(mk["s"], P, pr, mode=RAP_PRICE_MODE)
    r = pr["disc"]
    for j in ALT_IDS:
        a = ALTS[j]
        o = res[j]
        rec, inv, _ = o["gens"][-1]
        L = o["L"]
        rho, h = RHO[a["grad"]], a["h"]
        M = rho * h
        Pm = mix_price(a, rec, inv, P, pr)
        C_A = h * Pm + pr["P_tack"]                                       # construction (A1-A5), EUR/m2
        C_C = pr["P_mill"] * h * 100.0 - M * (inv["psi_a"] + inv["psi_u"]) * pr["p_RAPm"] / 1000.0   # C1 - sale of millings
        kiln = s_elt * ELT["LHV"] * (rec["crw"] + rec["crd"]) * M * pr["p_coal"]   # replacement kiln fuel, EUR/m2
        Lb = L_PAVEMENT[a["grad"]]
        C_B = pr["P_base"] * a["dbase"]                                   # structural compensation, EUR/m2
        f = crf(r, L)
        o["EAC"] = f * (C_A + C_C * (1 + r) ** (-L)) + crf(r, Lb) * C_B
        o["EACsys"] = o["EAC"] + f * kiln
        o["LCC0"] = (C_A + C_C) / L + C_B / Lb
        lab = (h * (LAB["drain"] if a["grad"] == "open" else LAB["wear"]) + LAB["tack"] + LAB["mill"] * h * 100.0)
        o["hours"] = lab / pr["w_lab"] / L + LAB["base"] * a["dbase"] / pr["w_lab"] / Lb
        o["acc"] = o["hours"] / pr["h_year"] * ACC_NONFATAL           # expected non-fatal accidents m-2 yr-1
        o["fat"] = o["hours"] / pr["h_year"] * ACC_FATAL
        if return_parts:
            o["parts"] = dict(Pm=Pm, C_A=C_A, C_C=C_C, kiln=kiln, C_B=C_B, L=L, lab=lab)
        else:
            o.pop("gens", None)
    return res


def validation():
    """Bottom-up prediction of independent ANAS items at nominal inputs."""
    from bayes import nominal
    P = {k: np.array([v]) for k, v in nominal().items()}
    pr = {k: np.array([v]) for k, v in nominal_prices().items()}
    rows = []
    cases = [("D.01.021.e", "S", "PMB", "dense, hard-modified bitumen (S recipe)"),
             ("D.01.039.b", "DWR", None, "dense, wet AR (D-WR recipe without RAP)"),
             ("D.01.039.b", "GWR", None, "gap, wet AR (G-WR recipe without RAP)"),
             ("D.01.039.a", "DDR", None, "dense, dry CR + PMB (D-DR recipe without RAP)"),
             ("D.01.039.a", "GDR", None, "gap, dry CR + PMB (G-DR recipe without RAP)")]
    for item, j, b, lab in cases:
        a = virgin(j, b) if j != "S" else dict(ALTS["S"], binder=b)
        rec, inv = _mix(a, P)
        pred = float(mix_price(a, rec, inv, P, pr)[0])
        rows.append(dict(item=item, recipe=lab, anas=VALID[item], predicted=pred, error=pred / VALID[item] - 1))
    return rows
