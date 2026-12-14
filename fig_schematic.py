import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import *


def box(ax, x, y, w, h, text, fc="#ffffff", ec=BASE, fs=6.6, bold=False, color=INK, lw=0.7, r=0.012):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                       mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.15)
    return p


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=0.8, ls="-", rad=0.0, head=6):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"-|>,head_length={head * 0.06},head_width={head * 0.035}",
                        mutation_scale=10, color=color, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}",
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def make():
    fig = plt.figure(figsize=(W2, 128 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.674)
    ax.axis("off")
    # ------------------------------------------------------------- (a) product system
    ax.text(0.01, 0.660, "(a)", fontsize=9, va="top")
    gx = [0.13, 0.36, 0.64]
    titles = ["Generation 1", "Generation 2", "Generation g → ∞"]
    for k, (x0, t) in enumerate(zip(gx, titles)):
        w = 0.19
        ax.add_patch(FancyBboxPatch((x0, 0.385), w, 0.235, boxstyle="round,pad=0,rounding_size=0.01",
                                    fc="#ffffff", ec=BLACK, lw=0.8))
        ax.text(x0 + w / 2, 0.607, t, ha="center", va="center", fontsize=6.8, fontweight="bold")
        box(ax, x0 + 0.012, 0.548, w - 0.024, 0.042, "A1–A3  product\n(binder, CR, SBS, RAP, plant heat)",
            fc="#ffffff", ec=BLUE, lw=1.2, fs=5.6)
        box(ax, x0 + 0.012, 0.500, w - 0.024, 0.040, "A4–A5  haul, paving, tack coat", fc="#ffffff", fs=5.6)
        box(ax, x0 + 0.012, 0.452, w - 0.024, 0.040, "Service life $L_j$ (friction criterion)", fc="#ffffff",
            fs=5.6)
        box(ax, x0 + 0.012, 0.396, w - 0.024, 0.048, "C1–C4  milling, haul,\ncrushing to end-of-waste, landfill",
            fc="#ffffff", ec=ORANGE, lw=1.2, fs=5.6)
        for yy in (0.548, 0.500, 0.452):
            arrow(ax, x0 + w / 2, yy, x0 + w / 2, yy - 0.008, color=MUTED, lw=0.6, head=4)
    # own-millings loop between generations
    arrow(ax, gx[0] + 0.19, 0.42, gx[1], 0.565, color=BLUE, lw=1.0, rad=0.25)
    ax.text(0.345, 0.372, "own millings ($\\omega$)", fontsize=5.6, color=BLUE, ha="center")
    arrow(ax, gx[1] + 0.19, 0.42, gx[2], 0.565, color=BLUE, lw=1.0, rad=0.25)
    ax.text(0.59, 0.47, "…", fontsize=9, color=BLUE, ha="center")
    # market RAP into generation 1
    box(ax, 0.006, 0.535, 0.106, 0.05, "Market RAP\n(binder $b_c$, DoA)", fc="#ffffff", fs=5.6)
    arrow(ax, 0.106, 0.56, gx[0] + 0.012, 0.567, color=INK2, lw=0.8)
    # ELT stream
    box(ax, 0.006, 0.452, 0.106, 0.062, "End-of-life tyres\n→ crumb rubber\n(cut-off: grinding)",
        fc="#ffffff", fs=5.4)
    arrow(ax, 0.106, 0.49, gx[0] + 0.012, 0.553, color=INK2, lw=0.8, rad=-0.2)
    box(ax, 0.006, 0.388, 0.106, 0.050, "Counterfactual:\ncement-kiln fuel\n(replaces pet-coke)",
        fc="#ffffff", ec=MUTED, fs=5.2, color=INK2)
    ax.plot([0.057, 0.057], [0.438, 0.452], color=MUTED, lw=0.6, ls=(0, (2, 1.5)))
    ax.text(0.057, 0.375, "$s_{ELT}\\,\\Delta_{ELT}$ (consequential only)", fontsize=5.2, ha="center", color=INK2)
    # secondary material market
    xm = 0.855
    box(ax, xm, 0.550, 0.135, 0.055, "Asphalt recycling ($\\psi_a$)\ncredit: active binder\n+ aggregate",
        fc="#ffffff", fs=5.4)
    box(ax, xm, 0.495, 0.135, 0.045, "Unbound layers ($\\psi_u$)\ncredit: aggregate", fc="#ffffff", fs=5.4)
    box(ax, xm, 0.435, 0.135, 0.045, "Landfill / other ($\\psi_l$)\nno credit", fc="#ffffff", fs=5.4)
    for yy in (0.577, 0.517, 0.457):
        arrow(ax, gx[2] + 0.19, 0.42, xm, yy, color=ORANGE, lw=0.8, rad=0.0)
    ax.text(xm + 0.067, 0.405, "Module D: net flow\n(MFR − SM) × output quality", fontsize=5.4,
            ha="center", color=INK2)
    # ------------------------------------------------------------- (b) rules on the substitution axis
    ax.text(0.01, 0.345, "(b)", fontsize=9, va="top")
    x0, x1, yax = 0.07, 0.46, 0.215
    ax.plot([x0, x1], [yax, yax], color=INK2, lw=0.8)
    for t in [0, 0.25, 0.5, 0.75, 1.0]:
        xx = x0 + t * (x1 - x0)
        ax.plot([xx, xx], [yax - 0.006, yax + 0.006], color=INK2, lw=0.6)
        ax.text(xx, yax - 0.017, f"{t:.2g}", ha="center", va="top", fontsize=5.8, color=INK2)
    ax.text((x0 + x1) / 2, yax - 0.04, "substitution rate $s$ of RAP in the regional market", ha="center",
            fontsize=6.2)
    rules = [(0.0, "Cut-off\n(EN 15804 A–C)", 0.27), (0.2, "CFF\nA = 0.8", 0.255), (0.5, "CFF A = 0.5\n(≡ 50:50)", 0.27),
             (0.8, "CFF\nA = 0.2", 0.255), (1.0, "0:100 ≈\nEN 15804 A–C+D", 0.27)]
    for t, lab, yl in rules:
        xx = x0 + t * (x1 - x0)
        ax.plot([xx], [yax], marker="o", ms=4.5, color=BLUE, mec="white", mew=0.6, zorder=3)
        ax.plot([xx, xx], [yax + 0.007, yl - 0.022], color=BLUE, lw=0.7)
        ax.text(xx, yl, lab, ha="center", va="center", fontsize=5.6, color=INK)
    for t, lab in [(0.25, "IT"), (0.73, "ES"), (0.87, "DE")]:
        xx = x0 + t * (x1 - x0)
        ax.plot([xx], [yax - 0.065], marker="^", ms=5, color=ORANGE, mec="white", mew=0.5)
        ax.text(xx, yax - 0.085, lab, ha="center", va="top", fontsize=5.8, color=INK)
    ax.text(x0 - 0.01, yax - 0.065, "EAPA re-use\nshare (proxy)", ha="right", va="center", fontsize=5.4, color=INK2)
    ax.text((x0 + x1) / 2, 0.075,
            "Consequential benchmark: $Y = Y_{A–C} + r[sU_{in} + (1-s)U_u] - E_{out}[sU_{out} + (1-s)U_u]"
            " + s_{ELT}\\Delta_{ELT}m_{CR}$", ha="center", fontsize=5.8, color=INK)
    ax.text((x0 + x1) / 2, 0.045, "Attributional rules sit at fixed $s$; the market sets the true $s$.",
            ha="center", fontsize=5.8, color=INK2, style="italic")
    # ------------------------------------------------------------- (c) deterministic UQ pipeline
    ax.text(0.52, 0.345, "(c)", fontsize=9, va="top")
    steps = [("39 inventory values\nfor 9 inputs\n(LCIs, EPDs, agency)", 0.52),
             ("Conjugate Bayes\n(NIG) + 13\nelicited priors", 0.635),
             ("Isoprobabilistic\nmap\n$\\xi \\sim N(0, I_{22})$", 0.75),
             ("Smolyak grid\nGenz–Keister\n19,185 nodes", 0.865)]
    for txt, xx in steps:
        box(ax, xx, 0.238, 0.105, 0.068, txt, fc="#ffffff", fs=5.4)
    for xa, xb in [(0.625, 0.635), (0.74, 0.75), (0.855, 0.865)]:
        arrow(ax, xa, 0.2725, xb, 0.2725, color=INK2, lw=0.8, head=5)
    box(ax, 0.635, 0.155, 0.26, 0.055, "Polynomial chaos expansion (Hermite, degree 4)\n1,475 terms; validation $Q^2 > 0.995$",
        fc="#ffffff", ec=BLUE, lw=1.2, fs=5.8, bold=False)
    arrow(ax, 0.9175, 0.245, 0.82, 0.21, color=INK2, lw=0.8, head=5)
    outs = [("Sobol indices\n(analytical)", 0.52), ("FORM / SORM\nrank-reversal $P$", 0.635),
            ("Inverse FORM\n90 % intervals", 0.75), ("EVPPI\n(value of research)", 0.865)]
    for txt, xx in outs:
        box(ax, xx, 0.045, 0.105, 0.055, txt, fc="#ffffff", ec=ORANGE, lw=1.2, fs=5.6)
    for xx in (0.5725, 0.6875, 0.8025, 0.9175):
        arrow(ax, 0.765, 0.155, xx, 0.1, color=INK2, lw=0.7, head=5)
    save(fig, "Fig1_framework")


if __name__ == "__main__":
    make()
