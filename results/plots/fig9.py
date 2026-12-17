from decimal import Decimal, ROUND_CEILING
import numpy as np
from matplotlib import pyplot as plt, gridspec
from matplotlib.patches import Patch
from .common import FONT, MOLS, NAMES, save, table


def draw():
    UNITS = ["Panel", *MOLS]
    DISPLAY_NAMES = dict(zip(UNITS, ["Panel", *NAMES]))
    COLORS = ["#0F4D92", "#D4685F", "#DF8E87", "#EBB4AF", "#F6DAD8"]

    def outward_bound(x):
        return str(Decimal(str(x)).quantize(Decimal(".001"), rounding=ROUND_CEILING))

    METRICS = [
        ("risk", r"Risk ratio $R_V$", 0.8),
        ("MSE", r"MSE ratio $R_{\mathrm{MSE}}$", 1.0),
        ("label", r"Label ratio $R_{\mathrm{label}}$", 1.0),
    ]
    summary = {x["metric"]: x for x in table("bounds")}
    data = {}
    for met, tab, key, extra in [
        ("risk", "fixed", "mean_risk", 0),
        ("MSE", "fixed", "population_MSE", 0),
        ("label", "planned", "mean_nstar", 768),
    ]:
        lookup = {(x["molecule"], x["method"]): float(x[key]) + extra for x in table(tab)}
        for m in MOLS:
            data[met, m] = dict(estimate=lookup[m, "Delta"] / lookup[m, "SS"])
        data[met, "Panel"] = dict(
            estimate=float(summary[met]["estimate"]),
            upper_bound=float(summary[met]["upper_bound"]),
        )
    plt.rcParams.update(
        {
            "font.family": [FONT],
            "font.size": 8.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.0,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(190 / 25.4, 76 / 25.4))
    gs = gridspec.GridSpec(1, 3, figure=fig)
    for metric_idx, (metric, ylabel, gate) in enumerate(METRICS):
        ax = fig.add_subplot(gs[metric_idx])
        values = np.array([float(data[metric, unit]["estimate"]) for unit in UNITS])
        upper = float(data[metric, "Panel"]["upper_bound"])
        assert upper >= values[0]
        ax.plot(
            [-0.6, 4.4], [gate, gate], color="black", alpha=0.30, linewidth=1.0, linestyle="--", zorder=1
        )
        bars = ax.bar(np.arange(len(UNITS)), values, color=COLORS, label=UNITS, width=0.78, zorder=2)
        ax.errorbar(
            0,
            values[0],
            yerr=[[0], [upper - values[0]]],
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capthick=1.0,
            capsize=3.1,
            zorder=4,
        )
        for index, (bar, value) in enumerate(zip(bars, values)):
            if index == 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value - 0.055,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=7.45,
                    color="white",
                    zorder=5,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.022,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#222222",
                    zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
                )
        ax.text(
            0,
            upper + 0.032,
            "≤" + outward_bound(upper),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#111111",
            zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
        )
        ax.set_title(chr(97 + metric_idx), loc="left", fontsize=9.3, fontweight="bold", pad=5.5)
        ax.set_ylabel(ylabel, fontsize=9, labelpad=5)
        ax.set_xlim(-0.62, 4.58)
        ax.set_ylim(0, 1.12)
        ax.set_xticks([])
        ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
        ax.tick_params(axis="y", labelsize=8, length=3.5, width=0.85, pad=3)
    handles = [
        Patch(facecolor=color, edgecolor="none", label=DISPLAY_NAMES[unit])
        for unit, color in zip(UNITS, COLORS)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.99),
        fontsize=8.5,
        ncol=5,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=1.7,
    )
    fig.subplots_adjust(left=0.080, right=0.992, bottom=0.09, top=0.80, wspace=0.37)

    save(fig, "fig.7")
