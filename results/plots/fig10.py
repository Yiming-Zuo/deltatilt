import numpy as np
from .common import BLUE, CORAL, F, INK, axat, line, page, patch, save, table, title, topkey


def draw():
    r = table("reuse")
    assert len(r) == 6
    data = {(x["rule"], x["method"]): x for x in r}
    base = table("baseline")[0]
    f = page(72)
    specs = [
        ("population_RMSE", "Population error", "Population RMSE", 0.024, 0.005),
        ("free_energy_MAE", "Free-energy error", "Free-energy MAE (kcal/mol)", 0.047, 0.01),
    ]
    for idx, (key, txt, yl, top, dy) in enumerate(specs):
        ax = axat(f, [14, 104][idx], 18, 70, 42)
        title(f, [2, 92][idx], 12.2, "ab"[idx], txt)
        for k, rule in enumerate("PFM"):
            for j, method in enumerate(["SS", "Delta"]):
                v = F(data[rule, method][key])
                x = k + (j - 0.5) * 0.396
                ax.bar(x, v, width=0.377, color=[CORAL, BLUE][j], zorder=2)
                ax.text(
                    x,
                    v - top * 0.054 if j else v + top * 0.024,
                    f"{v:.4f}",
                    ha="center",
                    va="top" if j else "bottom",
                    fontsize=7.1,
                    color="white" if j else INK,
                    zorder=4,
                )
        ref = np.sqrt(F(base["population_MSE"])) if idx == 0 else F(base["deltaA_MAE_kcal_mol"])

        ax.axhline(ref, color=INK, ls=(0, (3.5, 2.8)), lw=1.0, zorder=3)
        ax.set_xlim(-0.48, 2.48)
        ax.set_ylim(0, top)
        ax.set_yticks(np.arange(0, top, dy))
        ax.set_xticks([0, 1, 2], ["Production", "Fixed weight", "Mixture"])
        ax.set_ylabel(yl)
        ax.tick_params(axis="x", length=0, pad=5)
    topkey(
        f,
        [
            patch(CORAL, "Single-source calibration"),
            patch(BLUE, "Δ-tilting"),
            line(INK, r"Uncalibrated $q_0$", marker="", ls="--", lw=1),
        ],
        90,
        4.3,
        sz=8.25,
        columnspacing=2.4,
    )
    save(f, "fig.9")
