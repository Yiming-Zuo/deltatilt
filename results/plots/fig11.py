import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from .common import BLUE, INK, RED, TEAL, at, axat, page, patch, save, table, title, topkey

METHODS = [
    ("Uncalibrated_q0", r"Base $q_0$", "#757E8C", "s"),
    ("SS_P", "SS", "#99743C", "v"),
    ("Delta_tilting_P", "Δ-tilting", BLUE, "o"),
    ("Delta_tilting_plus_CV", "Δ + CV", TEAL, "D"),
    ("CV_4source_q0", "CV", RED, "^"),
    ("Indirect_4source_MH", "Indirect", "#975B8B", "P"),
]
TIME = "cold_start_hours"
MSE = "population_MSE"


def matrix(f):
    rows = sorted(
        table("frontier"),
        key=lambda r: float(r[TIME]),
    )
    if any(min(float(r[TIME]), float(r[MSE])) <= 0 for r in rows):
        raise ValueError("Time and MSE must be positive")
    budgets = sorted({int(r["total_dft_labels"]) for r in rows})
    series = [
        sorted([r for r in rows if r["method_id"] == name], key=lambda r: int(r["total_dft_labels"]))
        for name, *_ in METHODS
    ]
    assert len(rows) == 30 and all(
        [int(r["total_dft_labels"]) for r in group] == budgets for group in series
    )

    def on(r):
        return not any(
            float(q[TIME]) <= float(r[TIME])
            and float(q[MSE]) <= float(r[MSE])
            and (float(q[TIME]) < float(r[TIME]) or float(q[MSE]) < float(r[MSE]))
            for q in rows
        )

    def ratio(r):
        best = min(float(q[MSE]) for q in rows if float(q[TIME]) <= float(r[TIME]))
        return float(r[MSE]) / best

    p = axat(f, 23, 14, 65.5, 49)
    p.set(
        xlim=(0, 5),
        ylim=(6, 0),
        xticks=np.arange(5) + 0.5,
        yticks=np.arange(6) + 0.5,
        xticklabels=[f"{n:,}" for n in budgets],
        yticklabels=[r[1] for r in METHODS],
        xlabel="DFT labels",
    )
    p.spines[:].set_visible(False)
    p.tick_params(length=0, pad=3.5, labelsize=7.65)
    cm = LinearSegmentedColormap.from_list("excess", ["#FDF6ED", "#F1AE91", "#C7574F", "#902E2E"])
    norm = LogNorm(vmin=1, vmax=25)
    for i, g in enumerate(series):
        for j, r in enumerate(g):
            q = ratio(r)
            color = BLUE if on(r) else cm(norm(q))
            p.add_patch(Rectangle((j, i), 1, 1, fc=color, ec="white", lw=0.8))
            p.text(
                j + 0.5,
                i + 0.5,
                f"{float(r[TIME]):.2f}",
                ha="center",
                va="center",
                fontsize=8.0,
                color="white" if on(r) or q > 6 else INK,
            )
    topkey(f, [patch(BLUE, "On frontier")], 18, 79.7, sz=7.5)
    c = axat(f, 37, 79.25, 51.5, 2.4)
    c.set_xscale("log")
    c.pcolormesh(
        np.geomspace(1, 25, 201),
        [0, 1],
        np.geomspace(1, 25, 200)[None, :],
        norm=norm,
        cmap=cm,
        rasterized=True,
    )
    c.set(yticks=[], xticks=[1, 2, 5, 10, 25], xticklabels=["1", "2", "5", "10", "25"])
    c.tick_params(axis="x", length=0, pad=1, labelsize=6.95)
    c.xaxis.set_minor_locator(NullLocator())
    c.spines[:].set_visible(False)
    at(f, 62.8, 76.55, "MSE / best within time", fontsize=7.3, ha="center")


def draw():
    f = page(85, 181)
    title(f, 1, 4, "a", "Cold-start time (h)")
    title(f, 96, 4, "b", "MSE ratio")
    lookup = {(r["overlap"], r["shared_error"]): r for r in table("regimes")}
    ys = ["high", "moderate", "poor"]
    a = axat(f, 117.2, 14, 61, 49)
    cm = LinearSegmentedColormap.from_list("ratio", ["#0F4D92", "#95BFE6", "#FAFAF8", "#F0B3A9", "#AE3934"])
    norm = TwoSlopeNorm(vmin=-np.log(2.6), vcenter=0, vmax=np.log(2.6))
    for i, base in enumerate(ys):
        cv = lookup[base, "near_zero"]["winner"] == "CV"
        a.add_patch(Rectangle((0, i), 0.83, 1, fc="#F9DBD5" if cv else "#BFD9F0", ec="white", lw=1.25))
        a.text(
            0.415,
            i + 0.5,
            "CV" if cv else "Δ",
            color="#883831" if cv else BLUE,
            fontsize=8.6,
            va="center",
            ha="center",
        )
        for k, rule in enumerate("MP"):
            for j, e in enumerate([0.15, 0.24]):
                r = lookup[base, str(e)]
                ratio = float(r["Delta_" + rule + "_MSE"]) / float(r["CV_MSE"])
                bg = cm(norm(np.log(ratio)))
                a.add_patch(Rectangle((0.83 + j, i + k * 0.5), 1, 0.5, fc=bg, ec="white", lw=0.5))
                a.text(
                    j + 1.33,
                    i + 0.25 + k * 0.5,
                    f"{rule}  {ratio:.2f}",
                    color="white" if bg[1] < 0.6 else INK,
                    va="center",
                    ha="center",
                    fontsize=8.4,
                )
        a.plot([0.83, 2.83], [i + 0.5] * 2, c="#59606A", lw=0.6, ls=(0, (3, 2)))
    for z in [1, 2]:
        a.axhline(z, lw=2, color="white")
    a.axvline(0.83, c="#676F77", ls=(0, (3, 3)), lw=0.62)
    a.set(
        xlim=(0, 2.83),
        ylim=(3, 0),
        xticks=[0.415, 1.33, 2.33],
        xticklabels=["Near zero", "0.15", "0.24"],
        yticks=[0.5, 1.5, 2.5],
        yticklabels=["High", "Moderate", "Poor"],
        ylabel="Overlap",
        xlabel="Shared error (kcal/mol)",
    )
    a.tick_params(length=0, labelsize=7.7)
    a.spines[:].set_visible(False)
    topkey(f, [patch(BLUE, "Δ-tilting favored"), patch(RED, "CV favored")], 143, 80.1, sz=7.6)
    matrix(f)
    save(f, "fig.10")
