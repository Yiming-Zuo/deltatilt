import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from .common import FONT, MOLS, NAMES, save, table


def draw():
    WIDTH, HEIGHT = 165, 84
    group_ids = list(range(1, 6))
    lookup = {(r["molecule"], int(r["group"])): r for r in table("groups")}
    assert len(lookup) == 20
    ratios = np.array(
        [
            [float(lookup[m, g]["delta_risk"]) / float(lookup[m, g]["ss_risk"]) for g in group_ids]
            for m in MOLS
        ]
    )
    fallback = np.array([[lookup[m, g]["adopt"] != "True" for g in group_ids] for m in MOLS])
    per = {
        m: {
            "risk_ratio": sum(float(lookup[m, g]["delta_risk"]) for g in group_ids)
            / sum(float(lookup[m, g]["ss_risk"]) for g in group_ids)
        }
        for m in MOLS
    }
    rows = table("ablations")

    def risk(k):
        v = [float(r["mean_risk"]) for r in rows if r["variant"] == k]
        if len(v) != 4 or {r["molecule"] for r in rows if r["variant"] == k} != set(MOLS):
            raise ValueError(f"Expected four molecules for {k}")
        return sum(v)

    def rect(x, y, w, h):
        return [x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT]

    ORDER = [
        ("Delta_frozen", r"$\Delta$-tilting", "#0F4D92", "", 0.0),
        ("same_family", "Same-family only", "#AFE6E6", "/", 1.5),
        ("cross_family", "Cross-family only", "#FFE080", "/", 2.6),
        ("zero_diff", "Differences zeroed", "#D3D3D3", "", 4.0),
        ("energy_at_half", r"Energy fit ($q_0$)", "#B4E6B4", "/", 5.5),
        ("equal_energy", "Equal-weight mean", "#B4E6B4", chr(92), 6.6),
        ("signed_stacking", "Signed stacking", "#0F4D92", "/", 8.1),
    ]
    values = np.array([risk(k) / risk("SS") for k, *_ in ORDER])
    deltas = values - values[0]
    plt.rcParams.update(
        {
            "font.family": [FONT],
            "font.size": 8,
            "mathtext.fontset": "dejavusans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "hatch.linewidth": 0.45,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    fig.text(2 / WIDTH, 79 / HEIGHT, "a  Validation outcomes", fontsize=9, fontweight="bold", va="center")
    fig.text(84 / WIDTH, 79 / HEIGHT, "b  Ablations", fontsize=9, fontweight="bold", va="center")

    heat = fig.add_axes(rect(19, 28, 54, 45))
    cax = fig.add_axes(rect(19, 10.5, 54, 2.2))
    annotations = np.array(
        [
            [f"{value:.2f}" + ("\n(fallback)" if back else "") for value, back in zip(row, flags)]
            for row, flags in zip(ratios, fallback)
        ]
    )
    sns.heatmap(
        ratios,
        annot=annotations,
        fmt="",
        cmap="Reds",
        vmin=0.10,
        vmax=0.40,
        linewidths=0.5,
        linecolor="white",
        ax=heat,
        cbar_ax=cax,
        annot_kws={"fontsize": 7.5},
        cbar_kws={"orientation": "horizontal", "ticks": [0.1, 0.2, 0.3, 0.4]},
    )
    for txt in heat.texts:
        if float(txt.get_text().split()[0]) < 0.27:
            txt.set_color("#211D1F")
    heat.collections[0].colorbar.solids.set_rasterized(False)
    heat.set_yticks(np.arange(4) + 0.5)
    heat.set_yticklabels(
        [name + "\n" + rf"($R_V={per[m]['risk_ratio']:.3f}$)" for name, m in zip(NAMES, MOLS)],
        rotation=0,
        fontsize=7.5,
    )
    heat.set_xticks(np.arange(5) + 0.5)
    heat.set_xticklabels([str(g) for g in group_ids], fontsize=7.5)
    heat.tick_params(axis="both", length=0, pad=3)
    heat.set_xlabel("Calibration–validation group", fontsize=8, labelpad=4)
    cax.tick_params(labelsize=7.5, length=2.5, width=0.5, pad=2)
    cax.set_xlabel("Deployed risk / single-source risk", fontsize=7.5, labelpad=2)

    ax = fig.add_axes(rect(86, 10.5, 76, 48.5))
    bars = ax.bar(
        [row[4] for row in ORDER],
        values,
        width=1.05,
        color=[row[2] for row in ORDER],
        hatch=[row[3] for row in ORDER],
        edgecolor=["none", "#555555", "#555555", "none", "#555555", "#555555", "white"],
        linewidth=0,
        zorder=2,
    )
    ax.axhline(values[0], color=ORDER[0][2], ls="--", lw=1.1, alpha=0.7, zorder=3)
    ax.axhline(1, color="#A0A0A0", ls=":", lw=0.6, zorder=1)
    for index, (bar, value, delta) in enumerate(zip(bars, values, deltas)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 0.06,
            f"{value:.3g}",
            ha="center",
            va="top",
            fontsize=8,
            color="white" if index in (0, 6) else "black",
            zorder=5,
        )
        if index == 0:
            continue
        if delta > 0.035:
            x = bar.get_x() + bar.get_width()
            ax.annotate(
                "",
                xy=(x, value),
                xytext=(x, values[0]),
                arrowprops={"arrowstyle": "->", "color": "red", "lw": 1},
                zorder=4,
            )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.017,
            f"{delta:+.3f}" if abs(delta) > 1e-9 else "0.000",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="red",
            zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.1),
        )
    ax.set_ylim(0, max(values) + 0.30)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50])
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=7.5, length=3, width=0.7, pad=2)
    ax.set_ylabel("Panel risk ratio", fontsize=8.5, labelpad=4)

    legend_order = [0, 6, 3, 1, 2, 4, 5]
    fig.legend(
        [bars[index] for index in legend_order],
        [ORDER[index][1] for index in legend_order],
        loc="upper left",
        bbox_to_anchor=(85 / WIDTH, 75 / HEIGHT),
        fontsize=7.5,
        frameon=False,
        ncol=2,
        borderaxespad=0,
        handlelength=1.2,
        handletextpad=0.45,
        columnspacing=1.2,
        labelspacing=0.5,
    )

    save(fig, "fig.8")
