import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import NullLocator, AutoMinorLocator

# Journal style: full rectangular frame, inward major and minor ticks on all four sides, no grid, solid colours,
# editable text in vector output (TrueType in PDF/EPS, live text in SVG).
mpl.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.8,
    "axes.edgecolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000", "axes.labelcolor": "#000000",
    "text.color": "#000000", "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03, "hatch.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "lines.solid_capstyle": "butt",
})

# Solid categorical colours, in fixed order (as in stacked charts: black, purple, red, orange, blue, green, yellow, cyan)
BLACK, PURPLE, RED, ORANGE = "#000000", "#7030A0", "#FF0000", "#FF8C00"
BLUE, GREEN, YELLOW, CYAN = "#0000FF", "#00A651", "#FFC000", "#00B0F0"
STACK = [BLACK, PURPLE, RED, ORANGE, BLUE, GREEN, YELLOW, CYAN]
# legacy names used by the figure scripts
INK, INK2, MUTED, GRID, BASE, SURF = "#000000", "#222222", "#555555", "#bfbfbf", "#000000", "#ffffff"
AQUA, MAGENTA, VIOLET = GREEN, PURPLE, PURPLE
SEQ_BLUE = ["#e6e6ff", "#ccccff", "#b3b3ff", "#9999ff", "#8080ff", "#6666ff", "#4d4dff", "#3333ff", "#1a1aff",
            "#0000ff", "#0000cc", "#000099", "#000066"]
DIV_NEG, DIV_MID, DIV_POS = "#0000FF", "#FFFFFF", "#FF0000"


def tint(c, f=0.5):
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def shade(c, f=0.3):
    r, g, b = to_rgb(c)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


# Alternatives: one solid colour and one marker each; dry-process mixtures add a dashed line / hatched bar
ALT_STYLE = {
    "S":   dict(color=BLACK,  fill=BLACK,  hatch=None,   marker="s", mfc=BLACK,  ls="-"),
    "DR":  dict(color=PURPLE, fill=PURPLE, hatch=None,   marker="D", mfc=PURPLE, ls="-"),
    "DWR": dict(color=RED,    fill=RED,    hatch=None,   marker="o", mfc=RED,    ls="-"),
    "DDR": dict(color=ORANGE, fill=ORANGE, hatch="////", marker="p", mfc=ORANGE, ls=(0, (4, 1.5))),
    "GWR": dict(color=BLUE,   fill=BLUE,   hatch=None,   marker="^", mfc=BLUE,   ls="-"),
    "GDR": dict(color=CYAN,   fill=CYAN,   hatch="////", marker="v", mfc=CYAN,   ls=(0, (4, 1.5))),
    "OWR": dict(color=GREEN,  fill=GREEN,  hatch=None,   marker="<", mfc=GREEN,  ls="-"),
    "ODR": dict(color=YELLOW, fill=YELLOW, hatch="////", marker=">", mfc=YELLOW, ls=(0, (4, 1.5))),
}
ALT_NAME = {"S": "S (virgin HMA)", "DR": "D-R (WMA + RAP)", "DWR": "D-WR", "DDR": "D-DR", "GWR": "G-WR",
            "GDR": "G-DR", "OWR": "O-WR", "ODR": "O-DR"}
MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM


def panel_label(ax, s, x=-0.02, y=1.02):
    if s:
        ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, va="bottom", ha="right")


def frame(ax, cat_x=False, cat_y=False, minor=True):
    """Full box with inward ticks on all sides; categorical axes keep major ticks only."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(BLACK)
        sp.set_linewidth(0.8)
    ax.tick_params(which="both", direction="in", top=True, right=True, bottom=True, left=True)
    if minor and not cat_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    else:
        ax.xaxis.set_minor_locator(NullLocator())
    if minor and not cat_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    else:
        ax.yaxis.set_minor_locator(NullLocator())


def heat_frame(ax):
    """Heatmaps: black frame, no ticks (cells are categorical)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(BLACK)
        sp.set_linewidth(0.8)
    ax.tick_params(which="both", length=0, top=False, right=False)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


FIGDIR = "/home/claude/jcp/out/figs/"
DATADIR = "/home/claude/jcp/out/figdata/"


def save(fig, name):
    """PNG (600 dpi) for the manuscript; PDF, EPS and SVG with live, editable text."""
    for ext in ("png", "pdf", "eps", "svg"):
        fig.savefig(f"{FIGDIR}{name}.{ext}")
    plt.close(fig)


def dump(name, sheet, df):
    """Store the numbers plotted in a figure (collected into Figure_data.xlsx)."""
    os.makedirs(DATADIR, exist_ok=True)
    df.to_csv(f"{DATADIR}{name}__{sheet}.csv", index=False)
