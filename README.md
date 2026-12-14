# Code and data: End-of-life allocation rules as hidden market assumptions

This repository contains supplementary_information_4_model_code (Python code of the model, the uncertainty pipeline and the figures) and supplementary_informaton_2_data and supplementary_information_3_figure (spreadsheets in `supplementary_data/`) of the article below.




The scripts keep the figure keys of an earlier draft. Mapping to the submitted manuscript and supplementary_information_1:

| Script key / earlier number | Submitted manuscript |
|---|---|
| Fig. 1 (fig1_framework.js) | Fig. 1 |
| Fig. 2 (bayes) | Fig. S1 |
| Fig. 3 (epd) | Fig. S2 |
| Fig. 4 (cycles) | Fig. 2 |
| Fig. 5 (heat) | Fig. 3 |
| Fig. 6 (forest) | Fig. S3 |
| Fig. 7 (form) | Fig. 4 |
| Fig. 8 (sobol) | Fig. S4 |
| Fig. 9 (decision) | Fig. 5 |
| Fig. 10 (adpf) | Fig. 6 |
| Fig. 11 (validation) | Fig. S5 |
| fig_lcsa.py | Fig. 7 |
| Table 2 (tables_for_ms.py) | Tables S1 and S2 |
| Table 3 | Table S4.1 |
| Table 4 | Table S6 |
| Table 5 | Table S18 |
| lcsa.py, run_lcsa.py | Tables S19–S24 |
| corr_sens.py, form_tail_check.py | Table S25, Section S1.11 |



Python 3.10+ with numpy, scipy, pandas, matplotlib and chaospy (`pip install -r requirements.txt`).

| File | Purpose |
|---|---|
| `data_sources.py` | All published inventory data, data points for calibration (with sources), priors, fixed factors and market contexts |
| `bayes.py` | Conjugate Normal–Inverse-Gamma calibration and isoprobabilistic transforms of the 22 inputs |
| `model.py` | Multi-generation binder/rubber mass balance, EN 15804+A2 module inventory, end-of-life rules and consequential benchmark |
| `uq.py` | Smolyak sparse grids (Genz–Keister / Gauss–Hermite), Hermite polynomial chaos fitting, analytical Sobol indices |
| `reliability.py` | FORM (improved HL-RF), SORM (Breitung) and inverse FORM |
| `voi.py` | PCE-based EVPPI |
| `run_all.py` | Runs the full analysis and writes all result tables to `out/data/` |
| `run_extra.py` | External validation against EPDs, kiln-fuel sensitivity and US transferability test |
| `run_adpf.py` | Second indicator (ADP-fossil): PCE, Sobol indices, FORM/SORM, joint GWP–ADP-fossil probabilities (first-order system reliability), inverse FORM, EVPPI, binder bank |
| `run_figdata.py` | Data for the 100 % stacked charts: A1–A3 contribution analysis (Fig. 3c, d) and fate of the first-course binder (Fig. 4e) |
| `make_figdata.py` | Collects the plotted numbers of every figure into `Figure_data.xlsx` |
| `run_fig9_data.py` | Data for Fig. 9a, b: FORM estimates of the cumulative distribution of the consequential GWP differences D-DR − D-R and D-WR − D-R at the three markets (no sampling) |
| `run_adpf_part2.py` | The inverse-FORM, EVPPI and binder-bank steps of `run_adpf.py`, split by market so they can run in parallel (`q IT`, `q ES`, `q DE`, then `post`) |
| `figs_results.py`, `fig_graphical_abstract.py` | Figures 2–11 and the graphical abstract |
| `fig1_framework.js` | Fig. 1 as native, editable PowerPoint shapes (`node fig1_framework.js`; needs `pptxgenjs`); writes `Fig1_editable.pptx` (whole figure) and `Fig1_panels_editable.pptx` (one panel per slide), which are exported to PDF, PNG, EPS and SVG. `fig_schematic.py` is the earlier matplotlib draft of Fig. 1 and is kept for reference only |
| `tables_for_ms.py`, `make_supp.py` | Manuscript tables and supplementary material |

Run `python run_all.py`, `python run_extra.py` and `python run_adpf.py` (about one hour on one core; alternatively run its last steps in parallel with `run_adpf_part2.py`), then `python run_figdata.py`, `python run_fig9_data.py`, `node fig1_framework.js`, `python figs_results.py bayes epd cycles heat forest form sobol decision adpf validation`,
`python fig_graphical_abstract.py` and `python tables_for_ms.py`. No random sampling is used anywhere, so every run gives identical results.

Every figure is written as PNG (600 dpi) and as PDF, EPS and SVG with live, editable text; heatmaps are drawn as vector cells. `python make_figdata.py` writes the plotted values to `Figure_data.xlsx`.


## LCSA extension (life cycle costing and worker health and safety)

- `lcsa_data.py` – official 2024 prices (ANAS price list, Eurostat energy prices, World Bank coal, ECB rate), labour data,
  EU accident incidence rates in construction and the 4% EU financial discount rate, each with its source (Table S19).
- `lcsa.py` – bottom-up mixture cost from the same recipes and plant energy as the LCA, calibration of the non-material
  cost on ANAS items D.01.021.a and D.01.036.a, equivalent annual cost (agency and system), labour hours and expected
  accidents; `validation()` reproduces Table S20.
- `run_lcsa.py` – level-3 sparse-grid moments over 39 inputs, FORM/SORM per indicator, joint probabilities Phi_k
  (closed-form bivariate base, recursive quadrature), break-even service-life ratios over s = 0-1.
- `run_lcsa_market.py` – runs FORM/SORM and joint probabilities for one market (`python run_lcsa_market.py IT out/`).
- `fig_lcsa.py` – Fig. 7.
- `corr_sens.py` – correlation sensitivity: reruns FORM/SORM and Phi_3 with selected inputs correlated through a
  Gaussian copula (service-life ratios, recyclability inputs, binder prices); writes Table S25 (Section S1.11).
- `form_tail_check.py` – recomputes the one non-converged environmental FORM comparison (G-WR vs D-WR, CFF with
  A = 0.8, saturated market) by constrained optimization (SLSQP) from three starting points (Section S1.11).

No random sampling is used; every value in Tables S19-S25 and Fig. 7 is reproduced exactly. Requires numpy, scipy,
pandas, matplotlib and chaospy.


## Licence

The code is released under the MIT Licence (see `LICENSE`). The spreadsheets in `supplementary_data/` may be reused with attribution to the article.

## How to cite

Please cite the article and the archived version of this repository (see `CITATION.cff`; the DOI is shown on the Zenodo record of each release).
