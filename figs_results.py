import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

from style import *
from data_sources import ALT_IDS, PARAM_ORDER, PARAM_LABEL, DATA, MARKETS
from bayes import MARGINALS

D = "/home/claude/jcp/out/data/"
ORDER = ["S", "DR", "DWR", "DDR", "GWR", "GDR", "OWR", "ODR"]


# ------------------------------------------------------------------------------------------ Fig 2
def fig_bayes():
    names = [k for k in PARAM_ORDER if k in DATA]
    units = {"GWP_bit": "kg CO$_2$e kg$^{-1}$", "PENRE_bit": "MJ kg$^{-1}$", "GWP_SBS": "kg CO$_2$e kg$^{-1}$",
             "E_CR": "kWh t$^{-1}$ CR", "GWP_agg": "kg CO$_2$e t$^{-1}$", "E_el": "kWh t$^{-1}$ mix",
             "eta": "– (from NAPA burner fuel)", "b_c": "% (mass)", "f_tr": "L t$^{-1}$ km$^{-1}$"}
    pct = {"b_c"}
    fig = plt.figure(figsize=(W2, 118 * MM))
    gs = fig.add_gridspec(3, 3, hspace=0.78, wspace=0.22, left=0.03, right=0.985, top=0.95, bottom=0.14)
    rows = []
    for n, k in enumerate(names):
        ax = fig.add_subplot(gs[n // 3, n % 3])
        m = MARGINALS[k]
        sc = m.scale
        lo, hi = m.quantiles((0.002, 0.995))
        vals = np.array(DATA[k]["values"])
        lo, hi = min(lo, vals.min() * 0.9), max(hi, vals.max() * 1.1)
        x = np.linspace(lo, hi, 600)
        if sc == "log":
            z, jac = np.log(x), 1 / x
        elif sc == "logit":
            z, jac = np.log(x / (1 - x)), 1 / (x * (1 - x))
        else:
            z, jac = x, np.ones_like(x)
        post = stats.norm.pdf(z, m.mu, m.sd) * jac
        prior = stats.norm.pdf(z, m.prior["mu"], m.prior["sd"]) * jac
        f = 100 if k in pct else 1
        ax.plot(x * f, post / f, color=BLUE, lw=1.3, marker="o", ms=2.6, markevery=(0, 60), mec=BLUE,
                label="posterior predictive")
        ax.plot(x * f, prior / f, color=BLACK, lw=1.0, ls=(0, (3, 1.5)), marker="s", ms=2.4, markevery=(30, 60),
                mfc="white", mec=BLACK, label="prior predictive")
        ymax = max((post / f).max(), (prior / f).max())
        ax.plot(vals * f, np.full(vals.size, -0.07 * ymax), "|", color=RED, ms=7, mew=1.5, clip_on=False,
                label="published inventory value")
        q = m.quantiles((0.05, 0.5, 0.95))
        ax.set_ylim(-0.12 * ymax, 1.18 * ymax)
        ax.set_yticks([])
        # Fig. 2 keeps its open layout (no frame, outward ticks)
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(which="both", direction="out", top=False, right=False)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(f"{PARAM_LABEL[k]}  (n = {vals.size})", fontsize=7, loc="left", pad=3)
        ax.set_xlabel(units[k], fontsize=6.5, labelpad=1)
        lft = k == "eta"
        ax.text(0.02 if lft else 0.98, 0.95, f"{q[1] * f:.3g}\n[{q[0] * f:.3g}, {q[2] * f:.3g}]",
                transform=ax.transAxes, ha="left" if lft else "right", va="top", fontsize=5.8, color=INK)
        ax.set_xlim(lo * f, hi * f)
        if n == 0:
            hl = ax.get_legend_handles_labels()
        rows.append(pd.DataFrame(dict(input=k, x=x * f, posterior_pdf=post / f, prior_pdf=prior / f)))
        for v_ in vals:
            pass
    fig.legend(*hl, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.8, handlelength=2.2)
    dump("Fig2_bayes", "densities", pd.concat(rows))
    dump("Fig2_bayes", "inventory_values", pd.DataFrame([dict(input=k, value=v_ * (100 if k in pct else 1))
                                                          for k in names for v_ in DATA[k]["values"]]))
    save(fig, "Fig2_bayes")


def _stack100(ax, labels, shares, cats, colors, width=0.68):
    """100 % stacked vertical bars with black segment edges (shares: list of dict cat -> %)."""
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for c, col in zip(cats, colors):
        v = np.array([sh.get(c, 0.0) for sh in shares])
        ax.bar(x, v, bottom=bottom, width=width, color=col, edgecolor=BLACK, lw=0.6, label=c, zorder=2)
        bottom += v
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    frame(ax, cat_x=True)


def _bar_hatched(ax, y, w, color, hatch, height=0.62, left=0.0):
    """Solid bar with a white pattern (hatch) and a black outline."""
    ax.barh(y, w, left=left, height=height, color=color, edgecolor="white", hatch=hatch, lw=0, zorder=2)
    ax.barh(y, w, left=left, height=height, fill=False, edgecolor=BLACK, lw=0.6, zorder=3)


def fig_epd():
    e = pd.read_csv(D + "epd_nominal.csv")
    e = e[(e.market == "IT") & (e.gen == "g1")].set_index("alt").loc[ORDER]
    groups = [("A1", ["A1"], BLACK), ("A2", ["A2"], PURPLE), ("A3", ["A3"], RED), ("A4", ["A4"], ORANGE),
              ("A5", ["A5"], BLUE), ("C1–C4", ["C1", "C2", "C3", "C4"], GREEN)]
    fig = plt.figure(figsize=(W2, 165 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1, 1.0], wspace=0.08, hspace=0.50,
                          left=0.12, right=0.99, top=0.985, bottom=0.115)
    gs2 = gs[1, :].subgridspec(1, 2, wspace=0.22)
    ax = fig.add_subplot(gs[0, 0])
    y = np.arange(len(ORDER))[::-1]
    out = []
    for i, j in enumerate(ORDER):
        left = 0.0
        row = dict(alt=j)
        for gname, mods, col in groups:
            v = sum(e.loc[j, f"GWP_{m}"] for m in mods)
            ax.barh(y[i], v, left=left, height=0.62, color=col, edgecolor=BLACK, lw=0.5, zorder=2)
            left += v
            row[gname] = v
        dv = e.loc[j, "GWP_D"]
        ax.barh(y[i], dv, left=0, height=0.62, color=YELLOW, edgecolor=BLACK, hatch="////", lw=0.5, zorder=2)
        ax.plot([left + dv], [y[i]], marker="|", color=BLACK, ms=10, mew=1.6, zorder=4)
        ax.plot([left + dv], [y[i]], marker="|", color="white", ms=10, mew=0.5, zorder=5)
        ax.text(left + 2, y[i], f"{left:.0f}", va="center", fontsize=6.4, color=INK)
        row.update(D=dv, A_C=left, A_C_D=left + dv)
        out.append(row)
    ax.axvline(0, color=BLACK, lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([ALT_NAME[j] for j in ORDER])
    ax.set_xlabel("GWP-total per declared unit (kg CO$_2$e t$^{-1}$ mix)")
    ax.set_xlim(-10, 124)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    frame(ax, cat_y=True)
    handles = [Patch(fc=c, ec=BLACK, lw=0.5, label=g) for g, _, c in groups]
    handles += [Patch(fc=YELLOW, ec=BLACK, hatch="////", lw=0.5, label="D"),
                Line2D([], [], marker="|", ls="", color=BLACK, ms=8, mew=1.6, label="A–C + D")]
    ax.legend(handles=handles, ncol=8, loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=6.4,
              handlelength=1.2, columnspacing=0.9)
    panel_label(ax, "a")
    dump("Fig3_epd_modules", "a_GWP_by_module", pd.DataFrame(out))
    # (b) PENRM bank: declared (right, diagonal hatch) and leaving at C3 (left, horizontal "blind" pattern)
    ax = fig.add_subplot(gs[0, 1])
    inn = (e["PENRM_A1"] + e["PENRM_A5"]).values / 1000
    ret = e["PENRM_C3"].values / 1000
    for i in range(len(y)):
        _bar_hatched(ax, y[i], inn[i], BLUE, "////")
        _bar_hatched(ax, y[i], ret[i], RED, "-----")
        ax.text(inn[i] + 0.06, y[i], f"{inn[i] + ret[i]:.2f}", va="center", fontsize=6.2, color=INK)
    ax.axvline(0, color=BLACK, lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Material-inherent energy (GJ t$^{-1}$ mix)")
    ax.set_xlim(-3.4, 3.9)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    frame(ax, cat_y=True)
    hb = [Patch(fc=BLUE, ec="white", hatch="////", label="PENRM declared (A1, A5)"),
          Patch(fc=RED, ec="white", hatch="-----", label="PENRM leaving at C3 (to recycling)")]
    leg = ax.legend(handles=hb, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=6.4, ncol=1,
                    handlelength=2.0)
    for patch in leg.get_patches():
        patch.set_edgecolor("white")
    panel_label(ax, "b")
    dump("Fig3_epd_modules", "b_PENRM", pd.DataFrame(dict(alt=ORDER, declared_GJ_t=inn, leaving_C3_GJ_t=ret)))
    # (c, d) 100 % stacked contribution analysis of A1-A3
    c = pd.read_csv(D + "fig3_contrib.csv")
    procs = ["Bitumen", "SBS polymer", "Crumb rubber", "Aggregate", "Transport to plant (A2)", "Burner fuel (A3)",
             "Electricity and loader (A3)"]
    cols = [BLACK, PURPLE, RED, ORANGE, BLUE, GREEN, YELLOW]
    for k, (ind, ylab) in enumerate([("GWP", "Share of A1–A3 GWP-total (%)"), ("ADPF", "Share of A1–A3 ADP-fossil (%)")]):
        ax = fig.add_subplot(gs2[0, k])
        d = c[c.indicator == ind]
        shares = [d[d.alt == j].set_index("process")["share_pct"].to_dict() for j in ORDER]
        _stack100(ax, [SHORT_LBL[j] for j in ORDER], shares, procs, cols)
        ax.set_ylabel(ylab)
        ax.tick_params(axis="x", labelsize=6.4)
        tot = d.groupby("alt")["total_per_t"].first()
        for i, j in enumerate(ORDER):
            ax.text(i, 101.5, f"{tot[j]:.0f}" if ind == "GWP" else f"{tot[j] / 1000:.1f}", ha="center",
                    va="bottom", fontsize=5.6, color=INK)
        ax.text(1.0, 1.075, "total: kg CO$_2$e t$^{-1}$" if ind == "GWP" else "total: GJ t$^{-1}$",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=5.6, color=INK)
        panel_label(ax, "cd"[k])
        dump("Fig3_epd_modules", f"{'cd'[k]}_{ind}_contribution", d)
    hh = [Patch(fc=col, ec=BLACK, lw=0.6, label=p) for p, col in zip(procs, cols)]
    fig.legend(handles=hh, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=4, fontsize=6.6,
               handlelength=1.3, columnspacing=1.2)
    save(fig, "Fig3_epd_modules")


RULE_SHORT = {"cutoff": "Cut-\noff", "EN15804D": "EN\nA–C+D", "0:100": "0:100", "CFF0.5": "CFF\n0.5",
              "CFF0.2": "CFF\n0.2", "CFF0.8": "CFF\n0.8", "conseq": "Con-\nseq.", "conseq_noELT": "Cons.\nRAP"}
RULES7 = ["cutoff", "CFF0.8", "CFF0.5", "CFF0.2", "0:100", "EN15804D", "conseq"]
MK3 = ["IT", "ES", "DE"]


# ------------------------------------------------------------------------------------------ Fig 4
def fig_cycles():
    t = pd.read_csv(D + "trajectories.csv")
    s = pd.read_csv(D + "pce_summary.csv")
    bank = pd.read_csv(D + "binder_bank.csv")
    fate = pd.read_csv(D + "fig4_binder_fate.csv")
    fig = plt.figure(figsize=(W2, 196 * MM))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.92], hspace=0.50, wspace=0.28, left=0.085, right=0.985,
                          top=0.975, bottom=0.10)
    traj = []
    for k, rule in enumerate(["cutoff", "conseq"]):
        ax = fig.add_subplot(gs[0, k])
        ends = {}
        for j in ORDER:
            d = t[(t.market == "IT") & (t.alt == j)]
            L = d.t.values[0]
            starts = (d.gen.values - 1) * L
            x = np.concatenate([starts, [60.0]])
            y = np.concatenate([d[f"cum_{rule}"].values, [d[f"cum_{rule}"].values[-1]]])
            st = ALT_STYLE[j]
            ax.step(x, y, where="post", color=st["color"], lw=1.2, ls=st["ls"], zorder=2)
            ax.plot(starts, d[f"cum_{rule}"].values, ls="", marker=st["marker"], ms=3.2, mfc=st["mfc"], mec=BLACK,
                    mew=0.4, zorder=3)
            ends[j] = y[-1]
            traj.append(pd.DataFrame(dict(rule=rule, alt=j, year=starts, cumulative_GWP=d[f"cum_{rule}"].values)))
        order = sorted(ends, key=lambda j: ends[j])
        ymax = max(ends.values())
        gap = 0.045 * ymax
        pos, prev = {}, -1e9
        for j in order:
            p_ = max(ends[j], prev + gap)
            pos[j] = p_
            prev = p_
        for j in order:
            ax.plot([60.4, 61.6], [ends[j], pos[j]], color=BLACK, lw=0.4)
            ax.text(62, pos[j], SHORT_LBL[j], fontsize=5.8, va="center", color=INK)
        ax.set_xlim(0, 69)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
        ax.set_xlabel("Years since first construction")
        ax.set_ylabel("Cumulative GWP (kg CO$_2$e m$^{-2}$)")
        ax.set_ylim(0, ymax * 1.08)
        frame(ax)
        panel_label(ax, "ab"[k])
    dump("Fig4_cycles", "ab_cumulative", pd.concat(traj))
    # (c) first-cycle vs steady state
    ax = fig.add_subplot(gs[1, 0])
    rules = [("cutoff", BLUE, "o", "Cut-off"), ("EN15804D", RED, "s", "EN 15804 A–C+D"),
             ("conseq", GREEN, "D", "Consequential")]
    y = np.arange(len(ORDER))[::-1]
    rows = []
    for i, (r, c, mkr, lab) in enumerate(rules):
        v = []
        for j in ORDER:
            a = s[(s.market == "IT") & (s.alt == j) & (s.rule == r)].set_index("gen")["mean"]
            v.append(100 * (a["ss"] / a["g1"] - 1))
            rows.append(dict(rule=r, alt=j, pct_change=v[-1]))
        ax.plot(v, y + (1 - i) * 0.22, ls="", marker=mkr, ms=4.3, color=c, mec=BLACK, mew=0.4, label=lab)
    ax.axvline(0, color=BLACK, lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([ALT_NAME[j] for j in ORDER])
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    ax.set_xlabel("Steady state vs first cycle (% change in E[GWP], IT)")
    frame(ax, cat_y=True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.20), ncol=3, fontsize=6.2, handletextpad=0.2,
              columnspacing=1.0)
    panel_label(ax, "c")
    dump("Fig4_cycles", "c_steady_vs_first", pd.DataFrame(rows))
    # (d) binder-bank refund ratio
    ax = fig.add_subplot(gs[1, 1])
    rr = ["CFF0.8", "CFF0.5", "CFF0.2", "0:100", "EN15804D", "conseq_noELT"]
    xb = np.arange(len(rr))
    rows = []
    for m_i, (mk, c, h_) in enumerate(zip(MK3, [BLUE, RED, GREEN], [None, None, None])):
        v = [100 * bank[(bank.market == mk) & (bank.rule == r)]["ratio"].values[0] for r in rr]
        ax.bar(xb + (m_i - 1) * 0.26, v, width=0.24, color=c, edgecolor=BLACK, lw=0.5,
               label=MARKETS[mk]["label"], zorder=2)
        rows += [dict(market=mk, rule=r, refunded_pct=x_) for r, x_ in zip(rr, v)]
    ax.axhline(0, color=BLACK, lw=0.7)
    ax.set_xticks(xb)
    ax.set_xticklabels([RULE_SHORT[r] if r != "conseq_noELT" else "Conseq.\nRAP only" for r in rr], fontsize=6.3)
    ax.set_xlim(-0.6, len(rr) - 0.4)
    ax.set_ylim(0, 42)
    ax.set_ylabel("Extra binder burden of G-WR\nrefunded (%)")
    frame(ax, cat_x=True)
    ax.legend(loc="upper left", ncol=1, fontsize=6.0, handlelength=1.2, borderaxespad=0.4)
    panel_label(ax, "d")
    dump("Fig4_cycles", "d_refund", pd.DataFrame(rows))
    # (e) 100 % stacked fate of the first-course binder over successive millings
    cats = [("road_active", "Same road, active binder"), ("road_inactive", "Same road, inactive binder"),
            ("other_active", "Other asphalt, active binder"), ("other_inactive", "Other asphalt, inactive binder"),
            ("unbound", "Unbound layers"), ("landfill", "Landfill")]
    cols = [BLACK, PURPLE, RED, ORANGE, BLUE, GREEN]
    sub = gs[2, :].subgridspec(1, 6, wspace=0.10)
    ks = [1, 2, 3, 5, 10]
    combos = [(j, mk) for j in ["DR", "GWR"] for mk in MK3]
    for n, (j, mk) in enumerate(combos):
        ax = fig.add_subplot(sub[0, n])
        d = fate[(fate.alt == j) & (fate.market == mk)].set_index("millings").loc[ks]
        shares = [{lab: d.loc[k_, key] for key, lab in cats} for k_ in ks]
        _stack100(ax, [str(k_) for k_ in ks], shares, [lab for _, lab in cats], cols, width=0.72)
        ax.tick_params(axis="x", labelsize=6.3)
        ax.set_xlabel(f"Millings\n{SHORT_LBL[j]}, {MARKETS[mk]['label'].split(' (')[0].lower()}", fontsize=6.4)
        if n == 0:
            ax.set_ylabel("Share of first-course binder (%)")
            panel_label(ax, "e")
        else:
            ax.set_yticklabels([])
        dump("Fig4_cycles", f"e_binder_fate_{j}_{mk}", d.reset_index())
    hh = [Patch(fc=col, ec=BLACK, lw=0.6, label=lab) for (_, lab), col in zip(cats, cols)]
    fig.legend(handles=hh, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3, fontsize=6.6,
               handlelength=1.3, columnspacing=1.4)
    save(fig, "Fig4_cycles")


SHORT_LBL = {"S": "S", "DR": "D-R", "DWR": "D-WR", "DDR": "D-DR", "GWR": "G-WR", "GDR": "G-DR", "OWR": "O-WR",
             "ODR": "O-DR"}


# ------------------------------------------------------------------------------------------ Fig 5
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#00008B", BLUE, "#FFFFFF", RED, "#8B0000"])
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#9999FF", BLUE, "#00008B"])


def vheat(ax, M, cmap, norm=None, vmin=None, vmax=None):
    """Heatmap drawn as vector cells (editable in SVG/EPS), image-style orientation."""
    nr, nc = M.shape
    im = ax.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5, M, cmap=cmap, norm=norm, vmin=vmin,
                       vmax=vmax, shading="flat", edgecolors="face", linewidth=0.2)
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr - 0.5, -0.5)
    return im


def txtcol(rgba):
    """White text on dark cells, black on light cells (relative luminance)."""
    r, g, b = [((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in rgba[:3]]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.18 else INK


def fig_heat():
    s = pd.read_csv(D + "pce_summary.csv")
    s = s[s.gen == "ss"]
    M = np.zeros((len(ORDER), len(MK3) * len(RULES7)))
    R = np.zeros_like(M, dtype=int)
    ABS = np.zeros(M.shape[1])
    rows = []
    for mi, mk in enumerate(MK3):
        for ri, r in enumerate(RULES7):
            sub = s[(s.market == mk) & (s.rule == r)].set_index("alt")["mean"]
            col = mi * len(RULES7) + ri
            ranks = sub.loc[ORDER].rank().astype(int).values
            ABS[col] = sub["S"]
            for ai, j in enumerate(ORDER):
                M[ai, col] = 100 * (sub[j] / sub["S"] - 1)
                R[ai, col] = ranks[ai]
                rows.append(dict(market=mk, rule=r, alt=j, mean_GWP=sub[j], pct_vs_S=M[ai, col], rank=R[ai, col]))
    fig, ax = plt.subplots(figsize=(W2, 76 * MM))
    vmax = np.abs(M).max()
    norm = TwoSlopeNorm(0, -vmax, vmax)
    im = vheat(ax, M, DIV_CMAP, norm=norm)
    for (i, k), v in np.ndenumerate(M):
        col = txtcol(DIV_CMAP(norm(v)))
        if ORDER[i] == "S":
            ax.text(k, i - 0.12, f"{ABS[k]:.2f}", ha="center", va="center", fontsize=5.4, color=INK, style="italic")
        else:
            ax.text(k, i - 0.12, ("0" if round(v) == 0 else f"{v:+.0f}".replace("-", "−")), ha="center",
                    va="center", fontsize=5.6, color=col)
        ax.text(k, i + 0.25, f"#{R[i, k]}", ha="center", va="center", fontsize=4.8, color=col)
    for b in (len(RULES7) - 0.5, 2 * len(RULES7) - 0.5):
        ax.axvline(b, color=BLACK, lw=1.2)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([ALT_NAME[j] for j in ORDER])
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([RULE_SHORT[r] for r in RULES7] * 3, fontsize=5.2)
    for mi, mk in enumerate(MK3):
        ax.text(mi * len(RULES7) + 3, -0.95, MARKETS[mk]["label"] + f"  (s = {MARKETS[mk]['s']:.2f})",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    heat_frame(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("E[GWP] vs S under the same rule (%)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, direction="in")
    cb.outline.set_edgecolor(BLACK)
    dump("Fig5_rule_market_table", "matrix", pd.DataFrame(rows))
    save(fig, "Fig5_rule_market_table")


# ------------------------------------------------------------------------------------------ Fig 6
def fig_forest():
    q = pd.read_csv(D + "quantiles.csv")
    s = pd.read_csv(D + "pce_summary.csv")
    rules = [("cutoff", BLUE, "o", "Cut-off"), ("EN15804D", RED, "s", "EN 15804 A–C+D"),
             ("conseq", GREEN, "D", "Consequential")]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 84 * MM), sharey=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(ORDER))[::-1]
    rows = []
    for ax, mk in zip(axs, MK3):
        for i, (r, c, mkr, lab) in enumerate(rules):
            d = q[(q.market == mk) & (q.rule == r)].set_index("alt").loc[ORDER]
            mu = s[(s.market == mk) & (s.rule == r) & (s.gen == "ss")].set_index("alt").loc[ORDER]["mean"]
            yy = y + (1 - i) * 0.24
            ax.hlines(yy, d.q05, d.q95, color=c, lw=1.6)
            ax.plot(mu, yy, ls="", marker=mkr, ms=4, color=c, mec=BLACK, mew=0.4, label=lab)
            rows += [dict(market=mk, rule=r, alt=j, q05=d.loc[j, "q05"], mean=mu[j], q95=d.loc[j, "q95"])
                     for j in ORDER]
        ax.set_title(MARKETS[mk]["label"], fontsize=7.5, loc="left")
        ax.set_xlabel("GWP (kg CO$_2$e m$^{-2}$ yr$^{-1}$)")
        ax.set_xlim(0.4, 2.9)
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
        frame(ax, cat_y=True)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([ALT_NAME[j] for j in ORDER])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.55, -0.0), ncol=3, fontsize=6.6, handletextpad=0.3)
    for k, ax in enumerate(axs):
        panel_label(ax, "abc"[k])
    dump("Fig6_forest", "intervals", pd.DataFrame(rows))
    save(fig, "Fig6_forest")


# ------------------------------------------------------------------------------------------ Fig 7
def fig_form():
    f = pd.read_csv(D + "form_pairs.csv")
    pairs = ["DWR-DDR", "GWR-GDR", "OWR-ODR", "DWR-DR", "DDR-DR", "GWR-DWR", "DR-S", "GWR-S"]
    rules = ["cutoff", "CFF0.5", "0:100", "EN15804D", "conseq_noELT", "conseq"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 72 * MM), sharey=True, gridspec_kw=dict(wspace=0.05))
    cmap = LinearSegmentedColormap.from_list("div_r", ["#8B0000", RED, "#FFFFFF", BLUE, "#00008B"])
    rows = []
    for ax, mk in zip(axs, MK3):
        Pm = np.array([[f[(f.market == mk) & (f.pair == p) & (f.rule == r)]["p_sorm"].values[0] for r in rules]
                       for p in pairs])
        im = vheat(ax, Pm, cmap, vmin=0, vmax=1)
        for (i, k), v in np.ndenumerate(Pm):
            txt = "<0.01" if v < 0.01 else (">0.99" if v > 0.99 else f"{v:.2f}")
            ax.text(k, i, txt, ha="center", va="center", fontsize=5.6, color=txtcol(cmap(v)))
            rows.append(dict(market=mk, pair=pairs[i], rule=rules[k], p_sorm=v))
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels([RULE_SHORT[r] for r in rules], fontsize=5.6)
        ax.set_title(MARKETS[mk]["label"], fontsize=7.2, loc="left")
        heat_frame(ax)
    labels = {p: f"{SHORT_LBL[p.split('-')[0]]} < {SHORT_LBL[p.split('-')[1]]}" for p in pairs}
    axs[0].set_yticks(range(len(pairs)))
    axs[0].set_yticklabels([labels[p] for p in pairs])
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01)
    cb.set_label("P(first option has lower GWP)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, direction="in")
    cb.outline.set_edgecolor(BLACK)
    dump("Fig7_form", "probabilities", pd.DataFrame(rows))
    save(fig, "Fig7_form")


# ------------------------------------------------------------------------------------------ Fig 8
def fig_sobol():
    sd = pd.read_csv(D + "sobol_differences.csv")
    sd = sd[sd.market == "IT"]
    combos = [(p, r) for p in ["DWR-DDR", "GWR-GDR", "DWR-DR", "GWR-DWR", "DR-S", "GWR-S"]
              for r in ["cutoff", "EN15804D", "conseq"]]
    tot = sd.groupby("param")["ST"].max().sort_values(ascending=False)
    params = list(tot.index[:13])
    M = np.array([[sd[(sd.pair == p) & (sd.rule == r) & (sd.param == q)]["ST"].values[0] for (p, r) in combos]
                  for q in params])
    fig, ax = plt.subplots(figsize=(W2, 82 * MM))
    im = vheat(ax, M, SEQ_CMAP, vmin=0, vmax=1)
    for (i, k), v in np.ndenumerate(M):
        if v >= 0.03:
            ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=5.4, color=txtcol(SEQ_CMAP(v)))
    for b in range(3, len(combos), 3):
        ax.axvline(b - 0.5, color=BLACK, lw=1.2)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([PARAM_LABEL[q] for q in params])
    ax.set_xticks(range(len(combos)))
    ax.set_xticklabels([{"cutoff": "Cut-off", "EN15804D": "EN 15804", "conseq": "Conseq."}[r] for _, r in combos],
                       fontsize=5.6, rotation=90)
    for k in range(0, len(combos), 3):
        p = combos[k][0]
        ax.text(k + 1, -0.9, f"{SHORT_LBL[p.split('-')[0]]} − {SHORT_LBL[p.split('-')[1]]}", ha="center",
                va="bottom", fontsize=6.4, fontweight="bold")
    heat_frame(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Total Sobol index of the GWP difference", fontsize=6.5)
    cb.ax.tick_params(labelsize=6, direction="in")
    cb.outline.set_edgecolor(BLACK)
    dump("Fig8_sobol", "total_indices", pd.DataFrame(M, index=[PARAM_LABEL[q] for q in params],
                                                     columns=[f"{p} {r}" for p, r in combos]).reset_index())
    save(fig, "Fig8_sobol")


# ------------------------------------------------------------------------------------------ Fig 9
def fig_decision():
    """(a, b) distribution strips of the consequential GWP difference at the market points; (c) EVPPI."""
    from matplotlib.patches import Polygon
    ev = pd.read_csv(D + "evppi.csv")
    cdf = pd.read_csv(D + "fig9_market_cdf.csv")
    mp = pd.read_csv(D + "fig9_market_points.csv")
    MCOL = {"IT": BLUE, "ES": RED, "DE": GREEN}
    PAIRS = ["DDR-DR", "DWR-DR"]
    PAIRLAB = {"DDR-DR": "D-DR − D-R", "DWR-DR": "D-WR − D-R"}
    X = {("IT", 1.0): 0.0, ("IT", 0.44): 0.48, ("ES", 1.0): 1.25, ("ES", 0.44): 1.73,
         ("DE", 1.0): 2.5, ("DE", 0.44): 2.98}
    W = 0.36

    def stats_of(pair, m, se):
        c = cdf[(cdf.pair == pair) & (cdf.market == m) & np.isclose(cdf.s_elt, se)].sort_values("t")
        t, F = c.t.values, np.maximum.accumulate(c.cdf.values)
        dens = np.gradient(F, t)
        q = {p: float(np.interp(p, F, t)) for p in (0.005, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995)}
        return t, dens, q

    lims = []
    for pair in PAIRS:
        for (m, se) in X:
            lims += [stats_of(pair, m, se)[2][0.005], stats_of(pair, m, se)[2][0.995]]
    ylo, yhi = min(lims) - 0.02, max(lims) + 0.15
    fig = plt.figure(figsize=(W2, 92 * MM))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.62, 0.95], wspace=0.08, left=0.075, right=0.99,
                          top=0.93, bottom=0.25)
    rows = []
    for k, pair in enumerate(PAIRS):
        ax = fig.add_subplot(gs[0, k])
        ax.axhline(0, color=BLACK, lw=0.8, ls="--", zorder=1)
        for (m, se), x in X.items():
            t, dens, q = stats_of(pair, m, se)
            keep = (t >= q[0.005]) & (t <= q[0.995])
            tt, dd = t[keep], dens[keep] / dens[keep].max() * W
            poly = np.column_stack([np.r_[x + dd, x, x], np.r_[tt, tt[-1], tt[0]]])
            if se == 1.0:
                ax.add_patch(Polygon(poly, closed=True, fc=MCOL[m], ec=BLACK, lw=0.5, zorder=2))
            else:
                ax.add_patch(Polygon(poly, closed=True, fc="white", ec=MCOL[m], lw=0.8, hatch="//////", zorder=2))
                ax.add_patch(Polygon(poly, closed=True, fc="none", ec=BLACK, lw=0.5, zorder=2))
            xb = x - 0.07
            ax.plot([xb, xb], [q[0.05], q[0.95]], color=BLACK, lw=0.9, solid_capstyle="butt", zorder=3)
            ax.plot([xb, xb], [q[0.25], q[0.75]], color=BLACK, lw=3.2, solid_capstyle="butt", zorder=3)
            ax.plot(xb, q[0.5], marker="o", ms=3.2, mfc="white", mec=BLACK, mew=0.6, zorder=4)
            p = mp[(mp.pair == pair) & (mp.market == m) & np.isclose(mp.s_elt, se)].p_better_sorm.values[0]
            ax.text(x + 0.25, yhi - 0.012, f"{p:.2f}", ha="center", va="top", fontsize=5.8)
            rows.append(dict(panel="ab"[k], difference=PAIRLAB[pair], market=m, s_ELT=se, q05=q[0.05], q25=q[0.25],
                             median=q[0.5], q75=q[0.75], q95=q[0.95], P_rubberized_better=p))
            dump("Fig9_decision_voi", f"{'ab'[k]}_density_{m}_{se:g}",
                 pd.DataFrame(dict(dGWP=t, cdf=np.maximum.accumulate(
                     cdf[(cdf.pair == pair) & (cdf.market == m) & np.isclose(cdf.s_elt, se)].sort_values("t").cdf.values),
                     density=dens)))
        ax.text(-0.31, yhi - 0.012, "P =", ha="left", va="top", fontsize=5.8)
        ax.text(-0.31, yhi - 0.075, PAIRLAB[pair], ha="left", va="top", fontsize=6.2, fontweight="bold")
        ax.text(3.98, 0.008, "worse ↑", ha="right", va="bottom", fontsize=5.6)
        ax.text(3.98, -0.008, "better ↓", ha="right", va="top", fontsize=5.6)
        ax.set_xticks([0.3, 1.55, 2.8]); ax.set_xticklabels(MK3)
        ax.set_xlim(-0.4, 4.0); ax.set_ylim(ylo, yhi)
        if k == 0:
            ax.set_ylabel("ΔGWP, consequential (kg CO$_2$e m$^{-2}$ yr$^{-1}$)")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("RAP market")
        frame(ax, cat_x=True)
        ax.tick_params(axis="x", which="both", top=False)
        panel_label(ax, "ab"[k])
    dump("Fig9_decision_voi", "ab_summary", pd.DataFrame(rows))
    h = [Patch(fc=BLUE, ec=BLACK, lw=0.5, label="IT (saturated)"), Patch(fc=RED, ec=BLACK, lw=0.5, label="ES (intermediate)"),
         Patch(fc=GREEN, ec=BLACK, lw=0.5, label="DE (constrained)"),
         Patch(fc=BLACK, ec=BLACK, label="$s_{ELT}$ = 1 (tyres would fuel kilns)"),
         Patch(fc="white", ec=BLACK, hatch="//////", label="$s_{ELT}$ = 0.44 (Italian average)"),
         Line2D([], [], color=BLACK, lw=3.2, label="50 % interval"), Line2D([], [], color=BLACK, lw=0.9, label="90 % interval"),
         Line2D([], [], marker="o", ls="none", ms=3.2, mfc="white", mec=BLACK, label="median")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.075, 0.0), ncol=4, fontsize=6.0, columnspacing=1.2,
               handlelength=1.6, borderaxespad=0.2)
    # (c) EVPPI
    ax = fig.add_subplot(gs[0, 3])
    d = ev[(ev.decision == "dense") & (ev.rule == "conseq")]
    tops = d.groupby("param")["evppi"].max().sort_values(ascending=False).index[:8]
    yy = np.arange(len(tops))[::-1]
    rows = []
    for m_i, mkk in enumerate(MK3):
        v = [1000 * d[(d.market == mkk) & (d.param == p)]["evppi"].values[0] for p in tops]
        ax.barh(yy + (1 - m_i) * 0.26, v, height=0.24, color=MCOL[mkk], edgecolor=BLACK, lw=0.4, label=mkk, zorder=2)
        rows += [dict(market=mkk, input=PARAM_LABEL[p], evppi_g=x_) for p, x_ in zip(tops, v)]
    ax.set_yticks(yy)
    ax.set_yticklabels([PARAM_LABEL[p] for p in tops], fontsize=6.3)
    ax.set_ylim(-0.6, len(tops) - 0.4)
    ax.set_xlim(0, None)
    ax.set_xlabel("EVPPI (g CO$_2$e m$^{-2}$ yr$^{-1}$)")
    frame(ax, cat_y=True)
    ax.legend(loc="lower right", fontsize=6.2)
    panel_label(ax, "c")
    dump("Fig9_decision_voi", "c_evppi", pd.DataFrame(rows))
    save(fig, "Fig9_decision_voi")


def fig_validation():
    v = pd.read_csv(D + "validation.csv").set_index("alt")
    order = ["S", "DR", "DWR", "DDR", "GWR", "GDR", "OWR", "ODR"]
    refs = [
        ("Italy, porous WMA (EPDITALY0618)", [77.2, 69.2, 66.4, 63.7], "pts"),
        ("Italy, porous HMA (EPDITALY0617)", [81.9, 72.7], "pts"),
        ("UK surface courses (MPA, 2024)", [68.7, 60.3, 73.0], "pts"),
        ("US benchmark, 20th pct–average", (55.4, 72.6), "band"),
        ("Sweden, two plant declarations", (15.0, 36.0), "band"),
    ]
    n = len(order)
    yy = np.arange(n + len(refs) + 1)[::-1].astype(float)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 84 * MM), sharey=True,
                            gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.10))
    for ax, key, xmax in ((axs[0], "A13", 140), (axs[1], "A3", 45)):
        for k, j in enumerate(order):
            st = ALT_STYLE[j]
            ax.plot([v.loc[j, f"{key}_q05"], v.loc[j, f"{key}_q95"]], [yy[k]] * 2, color=st["color"], lw=2.2)
            ax.plot(v.loc[j, f"{key}_med"], yy[k], st["marker"], color=st["color"], mfc=st["mfc"], ms=5, mec=BLACK,
                    mew=0.5)
            if key == "A13":
                ax.plot(v.loc[j, "A13_med_local"], yy[k], "|", color=BLACK, ms=7, mew=1.2)
        ax.axhline(yy[n], color=BLACK, lw=0.6)
        ax.set_xlim(0, xmax)
        ax.set_ylim(yy[-1] - 0.7, yy[0] + 0.7)
        frame(ax, cat_y=True)
    ax = axs[0]
    for k, (lab, val, kind) in enumerate(refs):
        y = yy[n + 1 + k]
        if kind == "pts":
            ax.plot(val, [y] * len(val), "o", ms=4, color=BLACK, mfc="white", mew=1.0)
        else:
            ax.plot(val, [y, y], color="#808080", lw=5)
    ax.set_yticks([yy[k] for k in range(n)] + [yy[n + 1 + k] for k in range(len(refs))])
    ax.set_yticklabels([ALT_NAME[j] for j in order] + [r[0] for r in refs], fontsize=6.3)
    ax.set_xlabel("A1–A3 GWP (kg CO$_2$e t$^{-1}$)")
    ax.text(0.985, (yy[n + 3] - yy[-1] + 0.5) / (yy[0] - yy[-1] + 1.4),
            "Model: median and 90 % interval\n(inverse FORM); | = median with\na 30-km aggregate haul",
            transform=ax.transAxes, ha="right", va="center", fontsize=5.8, color=INK)
    panel_label(ax, "a")
    ax = axs[1]
    ax.plot([26.22 - 8.47, 26.22 + 8.47], [yy[n + 1]] * 2, color="#808080", lw=5)
    ax.plot(26.22, yy[n + 1], "|", color=BLACK, ms=8, mew=1.2)
    ax.plot([19.73, 28.05, 24.31, 23.09, 21.82], [yy[n + 3]] * 5, "o", ms=4, color=BLACK, mfc="white", mew=1.0)
    ax.text(44, yy[n + 1] - 0.55, "US plants, mean ± SD (NAPA SIP-108, n = 526)", ha="right", va="center",
            fontsize=5.6, color=INK)
    ax.text(44, yy[n + 3] - 0.55, "Italy, WMA EPDs (EPDITALY0618)", ha="right", va="center", fontsize=5.6,
            color=INK)
    ax.set_xlabel("A3 GWP (kg CO$_2$e t$^{-1}$)")
    panel_label(ax, "b")
    fig.subplots_adjust(left=0.24, right=0.99, top=0.96, bottom=0.13)
    dump("Fig11_validation", "model", v.reset_index())
    save(fig, "Fig11_validation")


# ------------------------------------------------------------------------------------------ Fig 10 (ADP-fossil)
IND_G = dict(color=BLUE, marker="o", mfc="white", ms=4.4, mew=1.2, label="GWP-total")
IND_F = dict(color=RED, marker="s", mfc=RED, ms=4.0, mew=0.5, label="ADP-fossil")


def _dumbbell(ax, yv, gv, fv):
    for y_, a_, b_ in zip(yv, gv, fv):
        ax.plot([a_, b_], [y_, y_], color=BLACK, lw=0.9, zorder=1)
    ax.plot(gv, yv, ls="", zorder=3, **{k: v for k, v in IND_G.items() if k != "label"}, mec=BLUE)
    ax.plot(fv, yv, ls="", zorder=4, **{k: v for k, v in IND_F.items() if k != "label"}, mec=BLACK)


def fig_adpf():
    g = pd.read_csv(D + "pce_summary.csv"); g = g[g.gen == "ss"]
    a = pd.read_csv(D + "adpf_pce_summary.csv"); a = a[a.gen == "ss"]
    fj = pd.read_csv(D + "adpf_form_joint.csv")
    combos = [("IT", "cutoff"), ("DE", "EN15804D"), ("IT", "conseq"), ("DE", "conseq")]
    alts = ["DR", "DWR", "DDR", "GWR", "GDR", "OWR", "ODR"]
    fig = plt.figure(figsize=(W2, 150 * MM))
    gs = fig.add_gridspec(1, 4, wspace=0.10, left=0.075, right=0.99, top=0.965, bottom=0.625)
    y = np.arange(len(alts))[::-1].astype(float)
    axs, rows = [], []
    for k, (mk, r) in enumerate(combos):
        ax = fig.add_subplot(gs[0, k], sharey=axs[0] if axs else None)
        axs.append(ax)
        mg = g[(g.market == mk) & (g.rule == r)].set_index("alt")["mean"]
        mf = a[(a.market == mk) & (a.rule == r)].set_index("alt")["mean"]
        gv = [100 * (mg[j] / mg["S"] - 1) for j in alts]
        fv = [100 * (mf[j] / mf["S"] - 1) for j in alts]
        ax.axvspan(0, 80, color=tint(RED, 0.90), zorder=0, lw=0)
        ax.axvline(0, color=BLACK, lw=0.7, zorder=1)
        _dumbbell(ax, y, gv, fv)
        ax.set_xlim(-60, 75)
        ax.set_xticks([-50, -25, 0, 25, 50])
        ax.set_ylim(-0.6, len(alts) - 0.4)
        ax.set_xlabel("vs S under the same rule (%)", fontsize=6.5)
        frame(ax, cat_y=True)
        if k:
            plt.setp(ax.get_yticklabels(), visible=False)
        panel_label(ax, "abcd"[k])
        rows += [dict(panel="abcd"[k], market=mk, rule=r, alt=j, GWP_pct_vs_S=x1, ADPF_pct_vs_S=x2)
                 for j, x1, x2 in zip(alts, gv, fv)]
    axs[0].text(72, y[0] + 0.3, "worse\nthan S", ha="right", va="top", fontsize=5.6, color=shade(RED, 0.35))
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([SHORT_LBL[j] for j in alts])
    dump("Fig10_adpf", "a_d_relative_to_S", pd.DataFrame(rows))

    # (e) probability on GWP vs probability on ADP-fossil
    ax = fig.add_axes([0.075, 0.155, 0.27, 0.27 * W2 / (150 * MM)])
    for (x0, y0) in ((0.5, 0.0), (0.0, 0.5)):
        ax.add_patch(plt.Rectangle((x0, y0), 0.5, 0.5, fill=False, hatch="\\\\\\\\", edgecolor=YELLOW, lw=0,
                                   zorder=0))
    ax.plot([0, 1], [0, 1], color="#808080", lw=0.7, ls=(0, (3, 2)), zorder=1)
    cls = {"cutoff": "attr", "CFF0.5": "attr", "CFF0.2": "attr", "CFF0.8": "attr", "0:100": "attr",
           "EN15804D": "attr", "conseq_noELT": "rap", "conseq": "elt"}
    cstyle = {"attr": (BLUE, "Attributional rules"), "rap": (GREEN, "Consequential, RAP market only"),
              "elt": (RED, "Consequential, RAP + tyres")}
    mks = {"IT": "o", "ES": "s", "DE": "^"}
    for c_, (col, lab) in cstyle.items():
        for mk, mk_m in mks.items():
            d = fj[(fj.market == mk) & (fj.rule.map(cls) == c_)]
            ax.plot(d.p_gwp, d.p_adpf, ls="", marker=mk_m, ms=3.8, color=col, mec=BLACK, mew=0.3, zorder=3)
    ax.text(0.53, 0.80, "better on both", ha="left", va="center", fontsize=6, color=INK)
    ax.text(0.02, 0.02, "worse on both", ha="left", va="bottom", fontsize=6, color=INK)
    ax.text(0.98, 0.02, "trade-off:\nbetter on GWP only", ha="right", va="bottom", fontsize=6, color=INK)
    ax.text(0.02, 0.98, "trade-off:\nbetter on ADP-fossil only", ha="left", va="top", fontsize=6, color=INK)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("P(first option lower), GWP-total")
    ax.set_ylabel("P(first option lower), ADP-fossil")
    frame(ax)
    panel_label(ax, "e")
    ANN = [("DE", "GWR-S", "EN15804D", "1", 0.035, -0.035), ("IT", "DR-S", "EN15804D", "2", -0.05, 0.03),
           ("IT", "DDR-DR", "conseq", "3", 0.035, 0.025), ("DE", "DWR-DR", "conseq", "4", 0.035, 0.03)]
    for (mk, pair, r, txt, dx, dy) in ANN:
        row = fj[(fj.market == mk) & (fj.pair == pair) & (fj.rule == r)].iloc[0]
        ax.plot(row.p_gwp, row.p_adpf, "o", ms=7.5, mfc="none", mec=BLACK, mew=0.8, zorder=6)
        ax.text(row.p_gwp + dx, row.p_adpf + dy, txt, fontsize=6.4, fontweight="bold", color=INK, ha="center",
                va="center", zorder=7)
    dump("Fig10_adpf", "e_probabilities", fj[["market", "pair", "rule", "p_gwp", "p_adpf", "p_both", "p_tradeoff"]])

    # (f) total Sobol indices of the difference to D-R, constrained market, EN 15804 A-C+D
    ax = fig.add_axes([0.70, 0.155, 0.29, 0.27 * W2 / (150 * MM) + 0.02])
    sg = pd.read_csv(D + "sobol_differences.csv"); sf = pd.read_csv(D + "adpf_sobol_differences.csv")
    blocks = [("DWR-DR", "lam_wet", "D-WR − D-R"), ("DDR-DR", "lam_dry", "D-DR − D-R")]
    yy, gv, fv, labs = [], [], [], []
    yk = 0.0
    nice = {"lam_wet": "Wet-AR life ratio λ$_{wet}$", "lam_dry": "Dry-CR life ratio λ$_{dry}$",
            "L_dense": "Base service life L$_0$", "DoA_c": "RAP binder activity DoA$_c$",
            "kap_psi": "Acceptance of rubberized RAP κ$_ψ$", "kap_R": "Rubberized RAP activity κ$_R$"}
    heads, srows = [], []
    for pair, life, title in blocks:
        heads.append((yk + 0.75, title))
        for prm in [life, "L_dense", "DoA_c", "kap_psi", "kap_R"]:
            sel = lambda d: d[(d.market == "DE") & (d.pair == pair) & (d.rule == "EN15804D") & (d.param == prm)]["ST"].values[0]
            yy.append(yk); labs.append(nice[prm]); gv.append(sel(sg)); fv.append(sel(sf))
            srows.append(dict(pair=pair, input=prm, ST_GWP=gv[-1], ST_ADPF=fv[-1]))
            yk -= 1
        yk -= 1.0
    _dumbbell(ax, np.array(yy), gv, fv)
    for yh, t in heads:
        ax.text(0.0, yh, t, ha="left", va="center", fontsize=6.4, fontweight="bold", color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels(labs, fontsize=6)
    ax.set_xlim(-0.02, 0.85)
    ax.set_ylim(min(yy) - 0.7, max(yy) + 1.3)
    ax.set_xlabel("Total Sobol index of the difference\n(constrained market, EN 15804 A–C+D)", fontsize=6.3)
    frame(ax, cat_y=True)
    ax.text(0.83, yy[2] - 0.0, "recyclability inputs matter\nfor fossil resources only", ha="right", va="center",
            fontsize=5.8, color=INK)
    panel_label(ax, "f")
    dump("Fig10_adpf", "f_sobol", pd.DataFrame(srows))

    # one legend for all panels, at the bottom
    hh = [Line2D([], [], ls="", **IND_G, mec=BLUE), Line2D([], [], ls="", **IND_F, mec=BLACK)]
    hh += [Line2D([], [], ls="", marker="o", color=col, mec=BLACK, mew=0.3, ms=4.5, label=lab)
           for col, lab in cstyle.values()]
    hh += [Line2D([], [], ls="", marker=m_, color=BLACK, mfc="white", ms=4.5, label=MARKETS[mk]["label"])
           for mk, m_ in mks.items()]
    fig.legend(handles=hh, loc="lower center", bbox_to_anchor=(0.52, 0.0), ncol=4, fontsize=6.3,
               handletextpad=0.3, columnspacing=1.2)
    save(fig, "Fig10_adpf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["bayes", "epd"]
    for w in which:
        globals()[f"fig_{w}"]()
