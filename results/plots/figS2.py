import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from .common import FONT, save, table


def draw():
    DISPLAY_NAMES = {"F1": "1,2-BDO", "F2": "MMEA", "F3": "MMP", "F4": "DEG"}
    MOLECULES = ("F1", "F2", "F3", "F4")
    METHODS = ("SS", "Delta")
    ENDPOINTS = ("fixed512", "selected")
    COLORS = {
        ("F1", "SS"): "#AADCA9",
        ("F1", "Delta"): "#8BCF8B",
        ("F2", "SS"): "#F4CBC7",
        ("F2", "Delta"): "#E9A6A1",
        ("F3", "SS"): "#D5E1F2",
        ("F3", "Delta"): "#B8C9E5",
        ("F4", "SS"): "#7097CA",
        ("F4", "Delta"): "#3775BA",
    }

    records = table("deployments")
    rows = {}
    for end, key in zip(ENDPOINTS, ["fixed512_hours", "cold_hours"]):
        for m in MOLECULES:
            for h in METHODS:
                sets = [
                    [
                        float(t[key])
                        for t in records
                        if t["molecule"] == m and t["method"] == h and t["group"] == str(i)
                    ]
                    for i in range(1, 6)
                ]
                assert all(len(g) == 4 for g in sets)
                means = np.mean(sets, axis=1)
                rows[end, m, h] = {"time_hours": np.mean(means), "sd_hours": np.std(means, ddof=1)}
    show_errorbars = True
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": FONT,
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(190 / 25.4, 95 / 25.4))
    positions, values, deviations, colors = [], [], [], []
    for endpoint_index, endpoint in enumerate(ENDPOINTS):
        for molecule_index, molecule in enumerate(MOLECULES):
            for method_index, method in enumerate(METHODS):
                row = rows[(endpoint, molecule, method)]
                positions.append(endpoint_index * 9.5 + molecule_index * 2 + method_index)
                values.append(float(row["time_hours"]))
                deviations.append(float(row["sd_hours"]))
                colors.append(COLORS[(molecule, method)])
    positions = np.asarray(positions)
    values = np.asarray(values)
    deviations = np.asarray(deviations)
    drawn_deviations = deviations if show_errorbars else np.zeros_like(deviations)
    ax.bar(
        positions,
        values,
        width=0.77,
        yerr=deviations if show_errorbars else None,
        color=colors,
        capsize=5,
        error_kw={"elinewidth": 1.05, "capthick": 1.05, "ecolor": "black"},
    )
    handles = [
        Patch(
            facecolor=COLORS[(molecule, method)],
            label=DISPLAY_NAMES[molecule] + ("  SS" if method == "SS" else "  Δ-tilting"),
        )
        for method in METHODS
        for molecule in MOLECULES
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        fontsize=10,
        ncol=2,
        handlelength=1.7,
        handletextpad=0.65,
        columnspacing=2.4,
        labelspacing=0.65,
        borderaxespad=0.65,
    )
    peak = float(np.max(values + drawn_deviations))
    label_pad = max(0.75, peak * 0.018)
    top = max(150, np.ceil((peak + label_pad) * 1.10 / 5) * 5)
    ax.set_xlim(-0.8, 17.3)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.tick_params(axis="y", labelsize=10, length=4, width=1)
    ax.set_xticks([3.5, 13.0])
    ax.set_xticklabels(["512 points", "Selected counts"], fontsize=11)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_ylabel("Cold-start time " + r"$\downarrow$" + "\n(h)", fontsize=12, labelpad=8)
    for position, value, deviation in zip(positions, values, drawn_deviations):
        ax.text(
            position, value + deviation + label_pad, f"{value:.1f}", ha="center", va="bottom", fontsize=10
        )
    fig.tight_layout(pad=1)

    save(fig, "fig.S2")
