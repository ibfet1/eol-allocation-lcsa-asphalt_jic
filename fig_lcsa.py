"""
Fig. 7: three-pillar results (GWP-total / ADP-fossil, life cycle cost, worker health and safety).
(a) expected annualized results relative to S, saturated (Italy-like) market, Italian 2024 prices
(b) correlation of the linearized limit states between indicators, all comparisons
(c) probability that the first option is better on all three pillars, on some but not all (trade-off) or on none,
    market-consistent set (consequential GWP, system cost, worker hours), three markets
(d, e) break-even service-life ratio over the substitution rate s, D-WR and D-DR against D-R
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from style import (BLACK, RED, ORANGE, BLUE, GREEN, PURPLE, INK, ALT_NAME, W2, MM, frame, heat_frame, tint)
from data_sources import MARKETS, ELICITED

D = "/home/claude/results/lcsa_out/"
DIV_CMAP = LinearSegmentedColormap.from_list("div", ["#00008B", BLUE, "#FFFFFF", RED, "#8B0000"])
ORDER = ["DR", "DWR", "DDR", "GWR", "GDR", "OWR", "ODR"]
COLS = [("GWP_EN15804D", "GWP\nA–C+D"), ("GWP_conseq", "GWP\nconseq."), ("ADPF_conseq", "ADP-fossil\nconseq."),
        ("EAC", "LCC\nagency"), ("EACsys", "LCC\nsystem"), ("acc", "Worker\naccidents")]
UNITS = {"GWP_EN15804D": ("{:.2f}", 1), "GWP_conseq": ("{:.2f}", 1), "ADPF_conseq": ("{:.1f}", 1),
         "EAC": ("{:.2f}", 1), "EACsys": ("{:.2f}", 1), "hours": ("{:.1f}", 1e3), "acc": ("{:.2f}", 1e6)}
PAIRS_B = [("DR-S", "D-R vs S"), ("GWR-S", "G-WR vs S"), ("DWR-DR", "D-WR vs D-R"), ("DDR-DR", "D-DR vs D-R"),
           ("DWR-DDR", "D-WR vs D-DR"), ("OWR-ODR", "O-WR vs O-DR")]
MK = ["IT", "ES", "DE"]
MKLAB = {"IT": "Sat.", "ES": "Int.", "DE": "Con."}


def txtcol(rgba):
    r, g, b = [((c / 12.92) if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in rgba[:3]]
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.18 else INK


def panel_a(ax, mom, rows_out):
    m = mom[mom.market == "IT"].pivot(index="alt", columns="indicator", values="mean")
    M = np.array([[100 * (m.loc[j, c] / m.loc["S", c] - 1) for c, _ in COLS] for j in ORDER])
    nr, nc = M.shape
    norm = TwoSlopeNorm(0, -45, 45)
    ax.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(1, nr + 2) - 0.5, M, cmap=DIV_CMAP, norm=norm,
                  shading="flat", edgecolors="face", linewidth=0.2)
    ax.pcolormesh(np.arange(nc + 1) - 0.5, np.array([-0.5, 0.5]), np.zeros((1, nc)), cmap=DIV_CMAP, norm=norm,
                  shading="flat")
    for k, (c, _) in enumerate(COLS):
        fmt, sc = UNITS[c]
        ax.text(k, 0, fmt.format(m.loc["S", c] * sc), ha="center", va="center", fontsize=7, style="italic", color=INK)
        for i, j in enumerate(ORDER):
            v = M[i, k]
            ax.text(k, i + 1, "0" if round(v) == 0 else f"{v:+.0f}".replace("-", "−"), ha="center", va="center",
                    fontsize=7, color=txtcol(DIV_CMAP(norm(v))))
            rows_out.append(dict(alt=j, indicator=c, mean=m.loc[j, c], mean_S=m.loc["S", c], pct_vs_S=v))
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(nr + 0.5, -0.5)
    ax.axhline(0.5, color=BLACK, lw=0.8)
    for b in (2.5, 4.5):
        ax.axvline(b, color=BLACK, lw=1.0)
    ax.set_yticks(range(nr + 1))
    ax.set_yticklabels(["S (absolute)"] + [ALT_NAME[j] for j in ORDER], fontsize=7)
    ax.set_xticks(range(nc))
    ax.set_xticklabels([l for _, l in COLS], fontsize=7)
    ax.xaxis.tick_top()
    heat_frame(ax)
    return norm


def panel_b(ax, jd, rows_out):
    sub = jd[jd.set == "3P_conseq"].set_index(["pair", "market"])
    y, ylab, yt = 0.0, [], []
    for pair, lab in PAIRS_B:
        for mk in MK:
            r = sub.loc[(pair, mk)]
            pa, pt, pn = r.p_all, r.p_tradeoff, r.p_none
            ax.barh(y, pa, color=BLUE, height=0.8, edgecolor=BLACK, linewidth=0.4)
            ax.barh(y, pt, left=pa, color="#FFFFFF", height=0.8, edgecolor=BLACK, linewidth=0.4, hatch="////")
            ax.barh(y, pn, left=pa + pt, color=RED, height=0.8, edgecolor=BLACK, linewidth=0.4)
            ax.text(-0.02, y, MKLAB[mk], ha="right", va="center", fontsize=7)
            rows_out.append(dict(pair=pair, market=mk, p_all_three_better=pa, p_tradeoff=pt, p_all_three_worse=pn))
            yt.append(y)
            y += 1.0
        ax.text(-0.17, y - 2.0, lab, ha="right", va="center", fontsize=7)
        y += 0.6
    ax.set_xlim(0, 1)
    ax.set_ylim(y - 0.5, -0.7)
    ax.set_yticks([])
    ax.set_xlabel("Probability (GWP conseq., system LCC, worker hours)")
    frame(ax, cat_y=True)
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.legend(handles=[Patch(facecolor=BLUE, edgecolor=BLACK, lw=0.4, label="Better on all three"),
                       Patch(facecolor="#FFFFFF", edgecolor=BLACK, lw=0.4, hatch="////", label="Trade-off"),
                       Patch(facecolor=RED, edgecolor=BLACK, lw=0.4, label="Worse on all three")],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7, handlelength=1.4,
              columnspacing=1.0, handletextpad=0.4)


def panel_c(ax, jd, rows_out):
    sets = jd[jd.set.isin(["4I_conseq", "4I_EN15804D"]) & (jd.n_ind == 4)]
    names = [("GWP–\nADP-f", 0), ("GWP–\nLCC", 1), ("GWP–\nsafety", 2), ("ADP-f–\nLCC", 3), ("LCC–\nsafety", 5)]
    vals = {n: [] for n, _ in names}
    for _, r in sets.iterrows():
        rh = [float(x) for x in r.rhos.split(";")]       # (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)
        for n, k in names:
            vals[n].append(rh[k])
            rows_out.append(dict(pair=r.pair, market=r.market, set=r.set, indicators=n.replace("\n", ""), rho=rh[k]))
    x0 = np.arange(len(names))
    for i, (n, _) in enumerate(names):
        v = np.array(vals[n])
        off = (np.arange(v.size) % 9 - 4) * 0.035
        ax.plot(i + off, v, "o", ms=2.6, mfc="none", mec=BLACK, mew=0.5)
        ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=BLACK, lw=1.8)
    ax.set_xticks(x0)
    ax.set_xticklabels([n for n, _ in names], fontsize=7, rotation=0)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0.4, 1.03)
    ax.set_ylabel("Correlation of limit states, ρ")
    frame(ax, cat_x=True)


LINES = [("GWP_conseq_sELT1", "GWP, kiln tyres",
          dict(color=RED, lw=1.4, ls="-", marker="o", mfc=RED)),
         ("GWP_conseq_sELT0.44", "GWP, $s_{ELT}$ = 0.44",
          dict(color=ORANGE, lw=1.1, ls=(0, (4, 1.6)), marker="s", mfc=ORANGE)),
         ("GWP_conseq_sELT0", "GWP, no kiln use",
          dict(color=PURPLE, lw=1.1, ls=(0, (1, 1.2)), marker="^", mfc=PURPLE)),
         ("ADPF_conseq_sELT1", "ADP-fossil, kiln tyres",
          dict(color=BLACK, lw=1.1, ls=(0, (5, 1.5, 1, 1.5)), marker="D", mfc="white")),
         ("EACsys_sELT1", "LCC (system)",
          dict(color=BLUE, lw=1.4, ls="-", marker="v", mfc=BLUE)),
         ("hours", "Worker accidents",
          dict(color=GREEN, lw=1.4, ls="-", marker="P", mfc=GREEN))]
MARK = dict(ms=3.6, mec="white", mew=0.4, markevery=2)


def panel_be(ax, be, case, lam, col, rows_out, show_ylabel=True):
    sub = be[be.case == case]
    fam, prm, *_ = ELICITED[lam]
    lo, hi, med = prm["q05"], prm["q95"], prm["median"]
    ax.axhline(med, color=BLACK, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    ends = []
    for key, lab, st in LINES:
        d = sub[sub.indicator == key].sort_values("s")
        st2 = dict(MARK, **st)
        if st2["mfc"] == "white":
            st2["mec"] = st["color"]
            st2["mew"] = 0.7
        ax.plot(d.s, d.x_star, zorder=3, **st2)
        ends.append((float(d.x_star.iloc[-1]), lab, st2))
        for _, r in d.iterrows():
            rows_out.append(dict(case=case, indicator=key, s=r.s, breakeven_life_ratio=r.x_star))
    for mk in MK:
        ax.axvline(MARKETS[mk]["s"], color=BLACK, lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.text(MARKETS[mk]["s"] - 0.012, 1.585, MKLAB[mk], ha="right", va="top", fontsize=7, rotation=90)
    ends.append((med, "Prior median", None))
    # direct labels at the right end, de-overlapped
    ends.sort(key=lambda e: e[0])
    ys = [e[0] for e in ends]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + 0.055)
    for (y0, lab, st2), y in zip(ends, ys):
        if st2 is None:
            ax.plot([1.05, 1.11], [y, y], color=BLACK, lw=0.6, ls=(0, (1, 1.5)), clip_on=False, zorder=4)
        else:
            ax.plot([1.08], [y], ls="none", marker=st2["marker"], ms=3.6, mfc=st2["mfc"],
                    mec=st2["mec"] if st2["mfc"] == "white" else st2["color"], mew=0.7, clip_on=False, zorder=4)
        ax.text(1.13, y, lab, ha="left", va="center", fontsize=7, color=BLACK)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0.72, 1.6)
    ax.set_xlabel("Substitution rate of RAP, $s$")
    if show_ylabel:
        ax.set_ylabel("Break-even life ratio vs D-R")
    frame(ax)


def build(save_to=None):
    import style  # noqa: F401  (rcParams)
    mom = pd.read_csv(D + "moments.csv")
    jd = pd.read_csv(D + "joint.csv")
    be = pd.read_csv(D + "breakeven.csv")
    out = {"a": [], "b": [], "c": [], "de": []}
    fig = plt.figure(figsize=(W2, 215 * MM))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.72, 2.6], hspace=0.13, left=0.13, right=0.84, top=0.94,
                             bottom=0.05)
    axa = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(2, 2, height_ratios=[1.3, 1.1], hspace=0.42, wspace=0.95)
    axb = fig.add_subplot(inner[0, 0])
    axc = fig.add_subplot(inner[0, 1])
    axd = fig.add_subplot(inner[1, 0])
    axe = fig.add_subplot(inner[1, 1])
    norm = panel_a(axa, mom, out["a"])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIV_CMAP), ax=axa, fraction=0.025, pad=0.01)
    cb.set_label("Expected value vs S (%)", fontsize=7)
    cb.ax.tick_params(labelsize=7, direction="in")
    cb.outline.set_edgecolor(BLACK)
    panel_c(axb, jd, out["b"])          # (b) correlation of limit states
    panel_b(axc, jd, out["c"])          # (c) joint three-pillar probabilities
    panel_be(axd, be, "DWR-DR", "lam_wet", RED, out["de"])
    panel_be(axe, be, "DDR-DR", "lam_dry", ORANGE, out["de"], show_ylabel=False)
    fig.canvas.draw()
    for ax, l, dx, dy in ((axa, "a", 0.095, 0.045), (axb, "b", 0.075, 0.012), (axc, "c", 0.115, 0.012),
                          (axd, "d", 0.075, 0.012), (axe, "e", 0.075, 0.012)):
        bb = ax.get_position()
        fig.text(bb.x0 - dx, bb.y1 + dy, f"({l})", fontsize=9, ha="left", va="bottom", color=BLACK)
    for ax, t in ((axd, "D-WR vs D-R"), (axe, "D-DR vs D-R")):
        ax.text(0.0, 1.025, t, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=BLACK)
    return fig, out
