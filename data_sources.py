"""
Real inventory data, data points for Bayesian calibration and fixed constants.
Every number carries a source key that maps to the reference list in REFS.

Units: mass in kg, energy in MJ, GWP in kg CO2e, distances in km, thickness in m.
"""
import numpy as np

# --------------------------------------------------------------------------------------
# 1. Wearing-course alternatives (Puccini et al., 2019, Coatings 9, 343: Tables 1-3, 5-7)
#    composition in kg per tonne of mix; binder: 'neat' bitumen, 'AR' asphalt rubber (wet,
#    20 % CR by binder mass), 'PMB' SBS-modified bitumen (dry-process mixes).
# --------------------------------------------------------------------------------------
ALTS = {
    #  id      label                          grad     binder  h(m)  agg      binder   RAP     CRdry  add   base_extra(m) source
    "S":   dict(label="HMA-S (virgin, reference)", grad="dense", binder="neat", h=0.04,
                agg=943.40, bnd=56.60, rap=0.0,    crd=0.0,  add=0.00, dbase=0.00, wma=False, src="Puccini2019"),
    "DR":  dict(label="WMA-R (25% RAP, unmodified)", grad="dense", binder="neat", h=0.04,
                agg=710.65, bnd=52.10, rap=237.00, crd=0.0,  add=0.25, dbase=0.00, wma=True, src="derived from DWR"),
    "DWR": dict(label="Dense, wet AR", grad="dense", binder="AR", h=0.03,
                agg=710.65, bnd=52.10, rap=237.00, crd=0.0,  add=0.25, dbase=0.01, wma=True, src="Puccini2019"),
    "DDR": dict(label="Dense, dry CR + PMB", grad="dense", binder="PMB", h=0.03,
                agg=698.95, bnd=52.00, rap=239.40, crd=9.40, add=0.25, dbase=0.01, wma=True, src="Puccini2019"),
    "GWR": dict(label="Gap, wet AR", grad="gap", binder="AR", h=0.03,
                agg=706.47, bnd=70.10, rap=223.20, crd=0.0,  add=0.23, dbase=0.01, wma=True, src="Puccini2019"),
    "GDR": dict(label="Gap, dry CR + PMB", grad="gap", binder="PMB", h=0.03,
                agg=670.96, bnd=69.80, rap=231.80, crd=27.20, add=0.24, dbase=0.01, wma=True, src="Puccini2019"),
    "OWR": dict(label="Open, wet AR", grad="open", binder="AR", h=0.04,
                agg=710.65, bnd=52.10, rap=237.00, crd=0.0,  add=0.25, dbase=0.01, wma=True, src="Puccini2019"),
    "ODR": dict(label="Open, dry CR + PMB", grad="open", binder="PMB", h=0.04,
                agg=694.05, bnd=52.00, rap=241.10, crd=12.60, add=0.25, dbase=0.01, wma=True, src="Puccini2019"),
}
ALT_IDS = list(ALTS.keys())
SHORT = {"S": "S", "DR": "D-R", "DWR": "D-WR", "DDR": "D-DR", "GWR": "G-WR",
         "GDR": "G-DR", "OWR": "O-WR", "ODR": "O-DR"}

# Base course (Puccini 2019, Table 3): kg per tonne; WMA, 30 % RAP
BASE = dict(agg=672.78, bnd=26.92, rap=300.00, crd=0.0, add=0.30, binder="neat", wma=True)
L_PAVEMENT = {"dense": 36.0, "gap": 36.0, "open": 31.0}   # years to full rehabilitation (Puccini Tables 5-6)

C_AR = 0.20                     # CR share of asphalt-rubber binder (Puccini 2019, Table 2)
X_SBS = 0.035                   # SBS share of PMB (Wildnauer et al., 2019, AI binder LCA main case)

# Densities (kg/m3): dense/gap from Giani et al. (2015): 1747.5 t / (1000 m x 15 m x 0.05 m)
RHO = {"dense": 1747.5e3 / (1000 * 15 * 0.05), "gap": 1747.5e3 / (1000 * 15 * 0.05),
       # open-graded: bulk density = Gmm x (1 - Va) with Gmm ~ 2.50 and Va ~ 0.20 (derived)
       "open": 2500.0 * (1 - 0.20)}

# --------------------------------------------------------------------------------------
# 2. Process data
# --------------------------------------------------------------------------------------
PROC = dict(
    # Plant
    T0=15.0,                       # ambient/reference temperature (degC), Chen & Wang 2018 used 60 degF
    T_HMA={"neat": 165.0, "PMB": 175.0, "AR": 180.0},   # production temperatures (degC):
    #   neat: between Puccini (2019) paving 160 degC and typical plant discharge;
    #   AR: 180 degC control in Rodriguez-Alloza & Gallego (2017); PMB between the two (assumption)
    AR_superheat=40.0,             # K, bitumen heated to ~200 degC for AR reaction (Lo Presti 2013; ASTM D6114 190-218 degC)
    E_AR_blend=2.63,               # kWh per t AR (Puccini 2019, from Farina et al. 2017)
    loader=0.160 / 0.907185,       # L diesel per t mix, plant equipment (NAPA baseline inventory, Mukherjee 2021, Table 2)
    # Specific heats (kJ/kg/K) and latent heat (kJ/kg) from Chen & Wang (2018), Eq. (1), converted from Btu/lb/degF
    c_agg=0.22 * 4.1868, c_bin=0.49 * 4.1868, c_w=1.00 * 4.1868, c_steam=0.50 * 4.1868, Lv=970 * 2.326,
    # Construction / end of life
    paving=(304.1 + 213.6) / 15000.0,   # L diesel per m2, paver + roller (Giani 2015, Table 6)
    tack_emulsion=0.6,                  # kg emulsion per m2 (Giani 2015) ...
    tack_bitumen_share=0.55,            # ... with 55 % bitumen (Giani 2015)
    milling=968.9 / (15000.0 * 0.05),   # L diesel per m3 milled (Giani 2015, Table 6)
    rap_processing=0.1 * 3.78541 / 0.907185 * 43.0 * 0.84,   # MJ diesel per t RAP processed (NAPA default 0.1 gal/short ton)
    landfill_loader=0.160 / 0.907185,   # L diesel per t landfilled (assumption: same intensity as plant equipment)
    # Crumb rubber production (per t CR): diesel and ELT collection (Puccini 2019 / Ecopneus)
    CR_diesel=0.83, CR_ELT_per_t=1.56, CR_collect_km=100.0,
)

DIST = dict(bitumen=100.0, PMB=110.0, agg=200.0, CR=320.0, add=340.0,   # Puccini 2019, Table 7
            to_site=70.0, to_plant=70.0, emulsion=150.0)                 # Puccini 2019; emulsion: Giani 2015

# --------------------------------------------------------------------------------------
# 3. Background emission and energy factors (fixed)
# --------------------------------------------------------------------------------------
GWP_CH4, GWP_N2O = 28.0, 265.0                     # IPCC AR5 GWP100 (Myhre et al., 2013)
NCV_DIESEL, RHO_DIESEL = 43.0, 0.84                # MJ/kg (IPCC 2006 Vol.2 Tab.1.2), kg/L (EN 590 range)
MJ_PER_L_DIESEL = NCV_DIESEL * RHO_DIESEL
UP_PETROL, UP_NG = 10.7, 12.8                      # g CO2e/MJ upstream, JEC WTT v5 via Scarlat et al. (2022) Tab.1
# g CO2e per MJ fuel: combustion (IPCC 2006 defaults) + upstream
EF_NG = 56.1 + 1e-3 * 1.0 * GWP_CH4 + 1e-3 * 0.1 * GWP_N2O + UP_NG                 # stationary, natural gas
EF_DSL_OFF = 74.1 + 1e-3 * 4.15 * GWP_CH4 + 1e-3 * 28.6 * GWP_N2O + UP_PETROL     # off-road diesel machinery
EF_DSL_ROAD = 74.1 + 1e-3 * 3.9 * GWP_CH4 + 1e-3 * 3.9 * GWP_N2O + UP_PETROL      # road transport diesel
KG_PER_L_OFF = EF_DSL_OFF * MJ_PER_L_DIESEL / 1000.0
KG_PER_L_ROAD = EF_DSL_ROAD * MJ_PER_L_DIESEL / 1000.0
EF_EL = 0.356                     # kg CO2e/kWh, Italy 2019 consumed electricity, life cycle (Scarlat et al. 2022)
PEF_EL = 2.1                      # primary energy factor (Directive (EU) 2018/2002)
PENRM_BIT = 40.2                  # MJ/kg, bitumen NCV (IPCC 2006 Vol.2 Tab.1.2)
SBS_PENRT, SBS_PENRM = (55.2 - 0.965 * 53.2) / 0.035, 40.0   # MJ/kg: from Asphalt Institute (2019) PED of SBS vs neat
                                                             # binder; PENRM share assumed
AGG_PENRE = (76.6 + 119.0) / 2     # MJ/t crushed aggregate: mean PENRE of EPDs BREG 000205 and NEPD-3259-1900

# Crumb rubber consequential term (ELT diverted from cement kiln co-incineration)
# LHV 7500-8000 kcal/kg (Bianco et al. 2021), petcoke substituted (Bianco et al. 2021), petcoke 97.5 g CO2/MJ (IPCC 2006),
# tyre composition: rubbers 60 %, carbon black 30 %, fillers 10 %, NR 20-25 % (Han et al. 2023) -> derived below.
ELT = dict(LHV=(31.4 + 33.5) / 2,                       # MJ/kg, ELT calorific value range (Bianco et al. 2021)
           EF_tyre=85.0, biomass=0.27,                    # g CO2/MJ before biomass fraction; biomass share (EU MRR 2018/2066,
                                                          # Annex VI Table 1, from WBCSD CSI)
           EF_petcoke=97.5 + UP_PETROL)                   # g CO2e/MJ, pet-coke combustion (MRR / IPCC 2006) + upstream
ELT["C_content"] = ELT["EF_tyre"] * ELT["LHV"] / 1000.0 * 12.0 / 44.0      # kg C per kg rubber
ELT["biogenic_share"] = ELT["biomass"]
DELTA_ELT_MEAN = ELT["LHV"] * (ELT["EF_petcoke"] - ELT["EF_tyre"] * (1 - ELT["biomass"])) / 1000.0

# --------------------------------------------------------------------------------------
# 4. Market contexts: destination of milled material (EAPA Asphalt in Figures; Dunn et al. 2022)
#    psi_a: hot/warm (and cold) asphalt recycling, psi_u: unbound layers, psi_l: landfill/other
#    s: substitution (scarcity) rate proxied by the asphalt re-use share
# --------------------------------------------------------------------------------------
MARKETS = {
    "IT": dict(label="Saturated (Italy-like)", psi_a=0.25, psi_u=0.50, psi_l=0.25, s=0.25,
               src="25 % re-use (EAPA 2020 via Dunn et al. 2022); remainder split assumed"),
    "ES": dict(label="Intermediate (Spain-like)", psi_a=0.73, psi_u=0.24, psi_l=0.03, s=0.73,
               src="EAPA (2023) Asphalt in Figures 2022, Table 5"),
    "DE": dict(label="Constrained (Germany-like)", psi_a=0.87, psi_u=0.13, psi_l=0.00, s=0.87,
               src="EAPA (2023) Asphalt in Figures 2022, Table 5"),
}
S_ELT_BASE = 1.0      # marginal ELT outlet = cement-kiln co-incineration (Bianco et al. 2021; Piao et al. 2022)
S_ELT_AVG = 0.44      # average Italian share to energy recovery (Bianco et al. 2021, Ecopneus 2019)

# --------------------------------------------------------------------------------------
# 5. Data points used for Bayesian calibration (each with source)
# --------------------------------------------------------------------------------------
# Unit conversions for US inventory data
SHORT_TON = 0.907185            # t per short ton
BTU_MJ = 1.055056e-3            # MJ per Btu
KG_PER_L_ROAD_TTW = (74.1 + 1e-3 * 3.9 * GWP_CH4 + 1e-3 * 3.9 * GWP_N2O) * MJ_PER_L_DIESEL / 1000.0   # combustion only

# NAPA industry-average plant inventory (Mukherjee, 2021): per short ton of mixture
NAPA = dict(elec_survey=3.32, elec_baseline=2.78,                 # kWh/short ton (34-plant survey; baseline plant, Table 2)
            energy_survey=2.89e5, energy_epd=2.90e5,              # Btu/short ton, total plant energy (survey; EPD programme)
            diesel_equipment=1.6e-4 * 1000.0,                     # L/short ton, diesel in plant equipment (Table 2)
            rap_diesel=0.1 * 3.78541,                             # L/short ton RAP processed (default)
            aggregate=1.761,                                      # kg CO2e/short ton aggregate (Table 6)
            truck=0.1514)                                         # kg CO2e per short ton-mile (Table 6)
_T_ref = PROC["T_HMA"]["neat"]
_wat = PROC["c_w"] * (100.0 - PROC["T0"]) + PROC["Lv"] + PROC["c_steam"] * (_T_ref - 100.0)
Q_REF_NOMINAL = ((ALTS["S"]["agg"] * PROC["c_agg"] + ALTS["S"]["bnd"] * PROC["c_bin"]) * (_T_ref - PROC["T0"])
                 + 0.0387 * ALTS["S"]["agg"] * _wat) / 1000.0        # kJ/kg = MJ/t at w_v = 3.87 %
_napa_burner = lambda E: (E * BTU_MJ - NAPA["elec_survey"] * 3.6 - NAPA["diesel_equipment"] * MJ_PER_L_DIESEL) / SHORT_TON

DATA = {
    # Bitumen, cradle-to-gate GWP (kg CO2e/kg): industry LCIs, a verified EPD and the database value used for the UK
    # industry-average asphalt EPDs.
    "GWP_bit": dict(unit="kg CO2e/kg", scale="log", values=[0.530, 0.637, 0.272, 0.510],
                    srcs=["Eurobitume (2025), LCA 4.0: refined bitumen, A1-A3, 530 kg CO2e/t",
                          "Asphalt Institute (2019), LCA of asphalt binder, Table 2: no additives, 0.637 kg CO2e/kg",
                          "Repsol, GlobalEPD EN15804-011 (AENOR, 2020): average conventional bitumen, 272 kg CO2e/t",
                          "ecoinvent 3.8 value adopted for UK industry-average asphalt EPDs (MPA, 2024): 510 kg CO2e/t"]),
    # Bitumen process energy excluding feedstock (MJ/kg) = total non-renewable primary energy - feedstock NCV (40.2 MJ/kg)
    "PENRE_bit": dict(unit="MJ/kg", scale="log", values=[45.3 - PENRM_BIT, 53.2 - PENRM_BIT],
                      srcs=["Repsol, GlobalEPD EN15804-011: ADPF 45,300 MJ/t minus feedstock NCV",
                            "Asphalt Institute (2019), Table 2: PED 53.2 MJ/kg minus feedstock NCV"]),
    # SBS: Asphalt Institute (2019) Table 2, 3.5 % SBS binder 0.765 vs unmodified 0.637 kg CO2e/kg
    "GWP_SBS": dict(unit="kg CO2e/kg", scale="log", values=[(0.765 - 0.965 * 0.637) / 0.035],
                    srcs=["Asphalt Institute (2019), Table 2: (0.765 - 0.965 x 0.637)/0.035"]),
    # Crumb rubber: electricity for ELT granulation (kWh per t CR), industry primary data
    "E_CR": dict(unit="kWh/t CR", scale="log", values=[406.25],
                 srcs=["Tushar & Giustozzi (2024), RMIT report for SSROC: CR producer primary data"]),
    # Crushed aggregate, A1-A3 GWP (kg CO2e/t): verified EPDs and the NAPA industry-average inventory
    "GWP_agg": dict(unit="kg CO2e/t", scale="log", values=[5.02, 6.36, 8.43, 3.64, NAPA["aggregate"] / SHORT_TON],
                    srcs=["Aggregate Industries, Glensanda granite, BREG EN EPD 000205 (BRE, 2018)",
                          "Aggregate Industries, Bardon Hill granite, BREG EN EPD 000206 (BRE, 2018)",
                          "DC Halsvik Aggregates, crushed stone, NEPD-3259-1900-EN (EPD-Norge, 2021)",
                          "Vilniaus karjerai, crushed gravel/stone, S-P-05181 (International EPD System, 2021)",
                          "NAPA industry-average aggregate (Mukherjee, 2021, Table 6): 1.761 kg CO2e/short ton"]),
    # Plant electricity (kWh/t mix)
    "E_el": dict(unit="kWh/t mix", scale="log", values=[NAPA["elec_survey"] / SHORT_TON, NAPA["elec_baseline"] / SHORT_TON],
                 srcs=["NAPA plant survey, 32 plants (Mukherjee, 2021): 3.32 kWh/short ton",
                       "NAPA baseline plant inventory (Mukherjee, 2021, Table 2): 2.78 kWh/short ton"]),
    # Plant thermal efficiency = theoretical heat of the reference hot mix (AP-42 median moisture 3.87 %) divided by
    # the NAPA burner fuel (total plant energy - electricity - equipment diesel); bounded below 1 on the logit scale
    "eta": dict(unit="-", scale="logit",
                values=[Q_REF_NOMINAL / _napa_burner(NAPA["energy_survey"]), Q_REF_NOMINAL / _napa_burner(NAPA["energy_epd"])],
                srcs=["NAPA plant survey, 34 plants (Mukherjee, 2021): 2.89e5 Btu/short ton total energy",
                      "NAPA EPD programme data (Mukherjee, 2021): 2.90e5 Btu/short ton total energy"]),
    # Binder content of market RAP (mass fraction): agency stockpile testing
    "b_c": dict(unit="-", scale="lin",
                values=[v / 100 for v in (6.3, 6.1, 5.8, 5.5, 5.4, 5.6, 4.9, 4.8, 5.5, 5.9, 5.5, 4.7, 5.5,
                                          4.9, 4.35, 4.47, 5.07, 5.23, 4.75, 4.7)],
                srcs=[f"MassDOT stockpile {i + 1} (Mogawer et al., 2020, Table 3.2, centrifuge)" for i in range(13)]
                     + [f"NCDOT plant {p} (Castorena et al., 2025, Table 3, ignition oven)" for p in "FHAKJIW"]),
    # Truck diesel intensity (L per t km)
    "f_tr": dict(unit="L/tkm", scale="log", values=[0.07547 / KG_PER_L_ROAD_TTW,
                                                    NAPA["truck"] / (SHORT_TON * 1.609344) / KG_PER_L_ROAD],
                 srcs=["DESNZ (2024) GHG conversion factors: articulated HGV, average laden, 0.07547 kg CO2e/tkm (combustion)",
                       "US EPA transport LCI in NAPA (Mukherjee, 2021, Table 6): 0.1514 kg CO2e per short ton-mile"]),
}

# Priors for the conjugate Normal-Inverse-Gamma model (on the transformed scale):
#   mu0: prior location, k0: prior pseudo-observations, a0: shape, s0: prior between-source SD (transformed scale)
PRIORS_NIG = {
    "GWP_bit":   dict(mu0=np.log(0.45), k0=0.5, a0=2.0, s0=0.40),
    "PENRE_bit": dict(mu0=np.log(6.0),  k0=0.5, a0=2.0, s0=0.50),
    "GWP_SBS":   dict(mu0=np.log(4.0),  k0=0.5, a0=2.0, s0=0.25),
    "E_CR":      dict(mu0=np.log(420.), k0=0.5, a0=2.0, s0=0.25),
    "GWP_agg":   dict(mu0=np.log(3.0),  k0=0.5, a0=2.0, s0=0.50),
    "E_el":      dict(mu0=np.log(4.0),  k0=0.5, a0=2.0, s0=0.35),
    "eta":       dict(mu0=np.log(0.8 / 0.2), k0=0.5, a0=2.0, s0=0.50),
    "b_c":       dict(mu0=0.050, k0=0.5, a0=2.0, s0=0.005),
    "f_tr":      dict(mu0=np.log(0.035), k0=0.5, a0=2.0, s0=0.25),
}

# Elicited priors (no likelihood data available; ranges from the literature cited in the paper)
ELICITED = {
    "w_v":     ("lognormal_q", dict(median=0.0387, q05=0.030, q95=0.050), "aggregate stockpile moisture",
                "US EPA AP-42, Section 11.1 (2000): bulk aggregate moisture typically 3-5 %"),
    "L_dense": ("lognormal_q", dict(median=6.5, q05=4.0, q95=10.5), "base service life of a dense wearing course (yr)",
                "case-study friction-based resurfacing interval of 6 yr (Puccini et al., 2019), widened to 4-10.5 yr"),
    # name: (family, params, description, sources)
    "w_R":     ("lognormal_q", dict(median=0.042, q05=0.028, q95=0.063), "RAP stockpile moisture",
                "Chen & Wang 2018 (2-6 %, Hossain et al.)"),
    "dT_W":    ("normal", dict(mean=30.0, sd=6.0), "WMA temperature reduction (K)",
                "Puccini 2019 (20-40 K); Rodriguez-Alloza & Gallego 2017 (30 K)"),
    "DoA_c":   ("beta_q", dict(mean=0.70, q05=0.50, q95=0.88), "degree of activity, conventional RAP binder",
                "Chen & Wang 2018 (0.5-1.0); Lo Presti et al. 2020"),
    "kap_R":   ("beta_q", dict(mean=0.75, q05=0.50, q95=0.95), "relative activity of rubberized RAP binder",
                "Lo Presti 2013; Rodriguez-Fernandez et al. 2020"),
    "omega_R": ("beta_q", dict(mean=0.50, q05=0.15, q95=0.85), "own rubberized millings share of RAP demand (g>=2)",
                "Lo Presti 2013 (15 % AR grindings); Giancontieri et al. 2024"),
    "kap_psi": ("beta_q", dict(mean=0.70, q05=0.40, q95=0.95), "relative acceptance of rubberized millings in asphalt",
                "no specification evidence; wide prior"),
    "g_open":  ("lognormal_q", dict(median=8.0 / 6.0, q05=8.0 / 6.0 / 1.17, q95=8.0 / 6.0 * 1.17),
                "open/dense friction-life ratio", "Puccini 2019 (Leopoldo data)"),
    "lam_RAP": ("lognormal_q", dict(median=1.00, q05=0.90, q95=1.10), "life ratio 25 % RAP WMA vs virgin HMA",
                "LTPP SPS-5: RAP and virgin overlays performed approximately the same over up to 17 years (FHWA 2011)"),
    "lam_wet": ("lognormal_q", dict(median=1.05, q05=0.88, q95=1.25), "life ratio wet AR vs unmodified",
                "Caltrans MTAG (2026): RHMA-G life expected to exceed Type A HMA (no numeric value); Puccini 2019; Tushar & Giustozzi 2024"),
    "lam_dry": ("lognormal_q", dict(median=1.00, q05=0.82, q95=1.18), "life ratio dry CR+PMB vs unmodified",
                "mixed field record: dry sections worse than controls in Oregon, >19 yr at Ravendale (Caltrans 2005); Puccini 2019"),
    "D_ELT":   ("normal", dict(mean=float(DELTA_ELT_MEAN), sd=0.18),
                "GHG of diverting 1 kg CR from cement kiln (kg CO2e/kg)",
                "derived: EU MRR 2018/2066 Annex VI (waste tyres 85.0, pet-coke 97.5 g CO2/MJ), WBCSD CSI biomass 27 %, upstream pet-coke 10.7 g/MJ, ELT calorific value 32.45 MJ/kg (Bianco et al. 2021)"),
}

PARAM_ORDER = ["GWP_bit", "PENRE_bit", "GWP_SBS", "E_CR", "GWP_agg", "E_el", "eta", "w_v", "b_c", "L_dense",
               "w_R", "dT_W", "DoA_c", "kap_R", "omega_R", "kap_psi", "g_open", "lam_RAP", "lam_wet", "lam_dry",
               "f_tr", "D_ELT"]

PARAM_LABEL = {
    "GWP_bit": "Bitumen GWP", "PENRE_bit": "Bitumen process energy", "GWP_SBS": "SBS GWP",
    "E_CR": "CR grinding electricity", "GWP_agg": "Aggregate GWP", "E_el": "Plant electricity",
    "eta": "Plant thermal efficiency", "w_v": "Aggregate moisture", "b_c": "Binder in market RAP",
    "L_dense": "Base service life", "w_R": "RAP moisture", "dT_W": "WMA temperature cut",
    "DoA_c": "RAP binder activity", "kap_R": "Rubberized RAP activity", "omega_R": "Own-millings reuse",
    "kap_psi": "Rubberized RAP acceptance", "g_open": "Open-graded life ratio", "lam_RAP": "RAP life ratio",
    "lam_wet": "Wet-AR life ratio", "lam_dry": "Dry-CR life ratio", "f_tr": "Truck fuel intensity",
    "D_ELT": "ELT kiln displacement",
}
