import numpy as np
from matplotlib.ticker import NullLocator
from .common import INK, at, axat, line, page, save, table, title, topkey, vals


def draw():
    rows = table("controlled")
    colors = ["#0F4D92", "#6CA66A", "#D88F8A", "#9A4D8E"]
    NOISE_LEVELS = sorted(set(vals(rows, "noise_level_vs")))
    x_values = np.unique(vals(rows, "capacity_spacing_t"))
    if len(NOISE_LEVELS) != 4 or len(x_values) != 6:
        raise ValueError("Expected four noise levels and six capacity gaps")
    fields = {
        "true_fraction": "theory_proj_fraction_train",
        "predicted_fraction": "fit_predicted_fraction",
        "optimal_coefficient": "theory_proj_weight",
        "coefficient": "fit_weight",
        "regret": "test_regret",
    }
    pairs = {(float(r["noise_level_vs"]), float(r["capacity_spacing_t"])): r for r in rows}
    assert len(pairs) == len(rows) == 24
    results = {
        name: np.array([[float(pairs[v, x][k]) for x in x_values] for v in NOISE_LEVELS])
        for name, k in fields.items()
    }
    fig = page(91, 190)
    xs = [14, 78, 142]
    axis = [axat(fig, x, 20, 46, 37 if i < 2 else 58) for i, x in enumerate(xs)]

    def gap(a, labels=True):
        a.set_xscale("log")
        a.set_xlim(0.96, 9.05)
        a.set_xticks(x_values, [f"{v:g}" for v in x_values])
        a.xaxis.set_minor_locator(NullLocator())
        a.tick_params(labelbottom=labels, labelsize=7.55, length=2.7)
        if labels:
            a.set_xlabel(r"Capacity gap $t$", fontsize=8.5, labelpad=4)

    at(fig, 1.4, 4.6, r"Training noise $V_s$", fontsize=8.3)
    topkey(
        fig,
        [line(c, f"{v:.1f}", ms=3.5) for c, v in zip(colors, NOISE_LEVELS)],
        76,
        4.6,
        sz=8.3,
        columnspacing=1.7,
    )
    topkey(
        fig,
        [line(INK, "Theory", marker=""), line(INK, "Prediction", ls="", open_=True, ms=4.2)],
        156,
        4.6,
        sz=8.25,
        columnspacing=1.6,
    )
    for i, lab in enumerate(["Corrective fraction", "Correction step", "Coefficient regret"]):
        title(fig, xs[i] - 12, 14, chr(97 + i), lab)
    for i, (truth, fit, ylab, extent, ticks, lim, dticks) in enumerate(
        [
            (
                "true_fraction",
                "predicted_fraction",
                "Fraction removed",
                (-0.028, 0.46),
                [0, 0.1, 0.2, 0.3, 0.4],
                6,
                [-5, 0, 5],
            ),
            (
                "optimal_coefficient",
                "coefficient",
                r"Step $w$",
                (-1.25, 1.62),
                [-1, -0.5, 0, 0.5, 1, 1.5],
                33,
                [-30, 0, 30],
            ),
        ]
    ):
        a = axis[i]
        gap(a, False)
        a.set(ylabel=ylab, ylim=extent, yticks=ticks)
        if i:
            a.axhline(0, ls=(0, (4, 3)), color="#999999", lw=0.7, zorder=0)
        d = axat(fig, xs[i], 62, 46, 16)
        gap(d)
        d.set(ylim=(-lim, lim), yticks=dticks)
        d.set_ylabel(r"Error ($10^{-3}$)", fontsize=7.85, labelpad=3)
        d.axhline(0, c="#666666", lw=0.72, zorder=0)
        for j, c in enumerate(colors):
            ideal, pred = results[truth][j], results[fit][j]
            a.plot(x_values, ideal, lw=1.4, c=c, zorder=2)
            a.plot(x_values, pred, ls="", marker="o", ms=4.15, mec=c, mew=1.05, mfc="white", zorder=4)
            # Error bars are grouped by noise within each t, in log-axis units.
            centers = x_values * np.exp(0.056 * (j - 1.5))
            d.bar(centers, 1000 * (pred - ideal), width=centers * 0.049, color=c, zorder=2)
    a = axis[2]
    gap(a)
    for j, c in enumerate(colors):
        a.plot(
            x_values,
            results["regret"][j] * 1e4,
            color=c,
            lw=1.5,
            marker="o",
            ms=4,
            mec="white",
            mew=0.55,
            solid_capstyle="round",
        )
    a.set_ylim(-0.045, 1.67)
    a.set_yticks([0, 0.4, 0.8, 1.2, 1.6])
    a.set_ylabel(r"Normalized regret ($\times 10^{-4}$)")
    save(fig, "fig.5")
