"""
Economic and social inventory data for the life cycle sustainability assessment (LCSA) extension: an environmental
life cycle costing (LCC) of the road agency's resurfacing costs and an S-LCA indicator for the health and safety of
workers. All prices are 2024 euros excluding VAT, from official published sources:

  ANAS (2024)   Listino prezzi 2024, Nuove costruzioni - Manutenzione programmata (NC-MP.2024 Rev.1), Italian national
                road agency. Item prices (D.*) include 15 % general expenses and 10 % contractor profit and exclude
                safety costs; elementary costs (CE.*) are direct costs. 'Pz. man.' = labour cost per unit of the item.
  Eurostat      Electricity and gas prices for non-household consumers, EU average, second half of 2024, excl. VAT
                (news release, 2025; nrg_pc_203, nrg_pc_205).
  World Bank    Commodity Markets (Pink Sheet), annual averages 2024: coal, South Africa 105.8 and Australia
                136.1 USD/t.
  ECB           Euro foreign exchange reference rate, 2024 average 1.0824 USD/EUR.
  EU (2018)     Commission Implementing Regulation (EU) 2018/2066, Annex VI: NCV of other bituminous coal 25.8 TJ/Gg.
  EU (2014)     Commission Delegated Regulation (EU) No 480/2014, Art. 19: 4 % real financial discount rate.
  Eurostat      Accidents at work, construction (NACE F), EU 2023: non-fatal 2 899 and fatal 6.3 per 100 000 persons
                employed; actual weekly hours in construction 38.9 h (2023).
  EU (2003)     Directive 2003/88/EC, Art. 7: at least four weeks of paid annual leave.

Price uncertainty: lognormal, median = official value. Where two official values bracket a quantity (coal: South
African and Australian benchmarks; labour: labourer and foreman rates) they define the 5-95 % range; otherwise an
elicited 5-95 % range of /1.2 to x1.2 (x/÷2 for the price of millings) represents 2022-2025 price volatility.
"""
import numpy as np

USD_EUR = 1.0824
NCV_COAL = 25.8                      # GJ/t
SG_UI = 1.15 * 1.10                  # ANAS: 15 % general expenses, 10 % profit on direct costs

# name: (median, q05, q95, unit, source)
PRICES = {
    "p_bit":  (0.66, 0.66 / 1.2, 0.66 * 1.2, "EUR/kg", "ANAS 2024 CE.4.1.a, neat bitumen"),
    "p_PMB":  (0.82, 0.82 / 1.2, 0.82 * 1.2, "EUR/kg", "ANAS 2024 CE.4.1, hard-modified bitumen"),
    "p_AR":   (0.81, 0.81 / 1.2, 0.81 * 1.2, "EUR/kg", "ANAS 2024 CE.4.45, hard-modified bitumen with crumb rubber"),
    "p_CR":   (0.35, 0.35 / 1.2, 0.35 * 1.2, "EUR/kg", "ANAS 2024 CE.4.40, crumb rubber"),
    "p_add":  (2.18, 2.18 / 1.2, 2.18 * 1.2, "EUR/kg", "ANAS 2024 CE.4.5, additive for bituminous binders"),
    "p_agg":  (12.90, 12.90 / 1.2, 12.90 * 1.2, "EUR/t", "ANAS 2024 CE.4.12, aggregate for bituminous mixtures"),
    "p_RAPm": (1.90, 1.90 / 2.0, 1.90 * 2.0, "EUR/t", "ANAS 2024 CE.4.30, sale of milled material (0.19 EUR/q)"),
    "p_gas":  (0.0624 / 3.6, 0.0624 / 3.6 / 1.2, 0.0624 / 3.6 * 1.2, "EUR/MJ",
               "Eurostat, non-household natural gas, EU H2 2024 excl. VAT (6.24 EUR/100 kWh)"),
    "p_el":   (0.1899, 0.1899 / 1.2, 0.1899 * 1.2, "EUR/kWh",
               "Eurostat, non-household electricity, EU H2 2024 excl. VAT (18.99 EUR/100 kWh)"),
    "p_coal": (np.sqrt(105.8 * 136.1) / USD_EUR / NCV_COAL / 1000.0, 105.8 / USD_EUR / NCV_COAL / 1000.0,
               136.1 / USD_EUR / NCV_COAL / 1000.0, "EUR/MJ",
               "World Bank Pink Sheet 2024 coal (South Africa, Australia), ECB 2024 rate, NCV 25.8 GJ/t"),
    "k_res":  (1.0, 1 / 1.2, 1.2, "-", "multiplier on the calibrated non-material cost of laid mixtures (ANAS D.01.021.a"
                                        " and D.01.036.a)"),
    "P_tack": (1.01, 1.01 / 1.2, 1.01 * 1.2, "EUR/m2", "ANAS 2024 D.01.043.2.a, tack coat with bituminous emulsion"),
    "P_mill": (0.53, 0.53 / 1.2, 0.53 * 1.2, "EUR/(m2 cm)", "ANAS 2024 D.01.052, milling of bituminous layers"),
    "P_base": (168.35, 168.35 / 1.2, 168.35 * 1.2, "EUR/m3", "ANAS 2024 D.01.005.a, base course, neat bitumen"),
    "w_lab":  (np.sqrt(24.64 * 30.91), 24.64, 30.91, "EUR/h",
               "ANAS 2024 CE.1.04 labourer 24.64 to CE.1.01 foreman 30.91 EUR/h"),
    "h_year": (38.9 * 46.0, 38.9 * 44.0, 38.9 * 48.0, "h/yr",
               "Eurostat 38.9 h/week (construction, 2023) x 44-48 weeks (Directive 2003/88/EC: >= 4 weeks leave)"),
    "disc":   (0.04, 0.03, 0.05, "1/yr", "Commission Delegated Regulation (EU) No 480/2014, Art. 19: 4 % real"),
}
PRICE_ORDER = list(PRICES.keys())

# reference items for the calibration of the non-material cost (EUR/m3 of compacted mixture, supplied and laid)
P_WEAR = 207.92                       # ANAS D.01.021.a wearing course type B, neat bitumen
P_DRAIN = 13.05 / 0.04                # ANAS D.01.036.a porous wearing course, hard-modified bitumen, 4 cm (13.05 EUR/m2)
# independent items used only for validation (EUR/m3)
VALID = {"D.01.021.e": 238.57,        # wearing course type B, hard-modified bitumen
         "D.01.039.b": 275.53,        # wearing course with SBR/NR (tyre rubber) modified bitumen, wet process
         "D.01.039.a": 291.02}        # wearing course with SBR/NR, dry process
# labour content of the items ('Pz. man.', EUR per unit)
LAB = dict(wear=16.53,                # EUR/m3, D.01.021.a (same for D.01.039.a/b)
           drain=1.61 / 0.04,         # EUR/m3, D.01.036.a (1.61 EUR/m2 at 4 cm)
           tack=0.18,                 # EUR/m2, D.01.043.2.a
           mill=0.16,                 # EUR/(m2 cm), D.01.052
           base=15.42)                # EUR/m3, D.01.005.a
# occupational accidents, construction, EU 2023, per person employed and year
ACC_NONFATAL = 2899.0 / 1e5
ACC_FATAL = 6.3 / 1e5
