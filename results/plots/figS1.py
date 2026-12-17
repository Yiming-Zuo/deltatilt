import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from .common import FONT, save, table


def draw():
    ROW_ORDER = [("aspirin", 96), ("aspirin", 32), ("3bpa", 96), ("3bpa", 32), ("3bpa", 64)]
    records = {(r["system"], int(r["weak_width"]), int(r["r"])): r for r in table("mechanism")}
    assert len(records) == 10
    values = np.array(
        [
            [
                float(records[m, w, r][k])
                for r in (1, 4)
                for k in ("predicted_fraction", "test_oracle_fraction")
            ]
            for m, w in ROW_ORDER
        ]
    )
    plt.rcParams.update(
        {
            "font.family": [FONT],
            "font.size": 10.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(190 / 25.4, 135 / 25.4))
    ax = fig.add_axes([0.24, 0.14, 0.60, 0.77])
    cax = fig.add_axes([0.885, 0.14, 0.022, 0.77])

    # Same Reds matrix, direct values and white cell borders as the source.
    hm = sns.heatmap(
        values,
        annot=True,
        vmin=0,
        vmax=0.20,
        fmt=".3f",
        cmap="Reds",
        linewidths=1.1,
        linecolor="white",
        ax=ax,
        cbar=True,
        cbar_ax=cax,
        annot_kws={"fontsize": 12},
    )
    colorbar = hm.collections[0].colorbar
    colorbar.solids.set_rasterized(False)
    colorbar.set_ticks([0, 0.05, 0.10, 0.15, 0.20])
    colorbar.set_ticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
    colorbar.ax.tick_params(labelsize=9, length=0, pad=6)
    colorbar.set_label("Corrective fraction", fontsize=10.5, rotation=270, labelpad=17)

    ax.set_yticks(np.arange(5) + 0.5)
    ax.set_yticklabels([f"128/{width}" for _, width in ROW_ORDER], rotation=0, fontsize=10.5)
    ax.set_xticks(np.arange(4) + 0.5)
    ax.set_xticklabels(["Predicted", "Measured", "Predicted", "Measured"], rotation=0, fontsize=10.5)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.text(1, -0.17, r"$r=1$", ha="center", va="bottom", fontsize=12)
    ax.text(3, -0.17, r"$r=4$", ha="center", va="bottom", fontsize=12)
    ax.text(-0.78, 1, "Aspirin", ha="right", va="center", fontsize=11, fontweight="medium", clip_on=False)
    ax.text(-0.78, 3.5, "3BPA", ha="right", va="center", fontsize=11, fontweight="medium", clip_on=False)
    ax.axhline(2, color="white", linewidth=3.3)
    ax.axvline(2, color="white", linewidth=3.3)

    save(fig, "fig.S1")
