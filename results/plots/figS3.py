import numpy as np
from matplotlib import pyplot as plt
from .common import FONT, save, table, vals


def traces():
    paths = {}
    rows = table("waves")
    for method in ("SS", "Delta"):
        tm = [0.0]
        stops = []
        for phase in ("calibration", "validation", "production_" + method):
            selected = sorted(
                [row for row in rows if row["phase"] == phase], key=lambda row: int(row["wave"])
            )
            if not selected:
                raise ValueError("Missing phase " + phase)
            seconds = vals(selected, "seconds")
            counts = np.array([int(row["completed"]) for row in selected])
            if any(counts[:-1] != 8) or not 1 <= counts[-1] <= 8 or min(seconds) <= 0:
                raise ValueError("Invalid wave size or duration")
            tm.extend(tm[-1] + np.repeat(seconds.cumsum(), counts) / 3600)
            stops.append(len(tm) - 1)
        if stops[:2] != [256, 768] or stops[-1] < 1280:
            raise ValueError("Incomplete calibration, validation or production trace")
        keep = np.r_[True, np.diff(tm) > 0] | np.r_[np.diff(tm) > 0, True]
        paths[method] = (np.array(tm)[keep], np.arange(len(tm))[keep], stops)
    return paths


def draw():
    paths = traces()
    COLORS = ["#9BC8FA", "#ffa8a6", "#13457E", "#850c0a"]
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": [FONT],
            "font.size": 15,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 2,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(14, 8))

    stop = max(a[0][-1] for a in paths.values())
    for panel, method in enumerate(("SS", "Delta"), 1):
        ax = fig.add_subplot(2, 1, panel)
        times, all_values, stops = paths[method]

        times = np.r_[times, stop * 1.045]
        all_values = np.r_[all_values, all_values[-1]]
        production = np.maximum(all_values - stops[1], 0)
        long_name = "single-source" if method == "SS" else "Δ-tilting"
        all_label = f"All DFT labels ({long_name})"
        production_label = f"Production DFT labels ({long_name})"
        if method == "SS":
            ax.fill_between(times, np.zeros_like(all_values), all_values, color=COLORS[1], label=all_label)
            ax.fill_between(
                times, np.zeros_like(production), production, color=COLORS[0], label=production_label
            )
        else:
            ax.fill_between(
                times,
                np.zeros_like(all_values),
                all_values,
                color=COLORS[1],
                hatch="\\\\\\",
                edgecolor="black",
                label=all_label,
            )
            ax.fill_between(
                times,
                np.zeros_like(all_values),
                all_values,
                color=COLORS[1],
                facecolor="none",
                edgecolor="white",
                linewidth=2,
            )
            ax.fill_between(
                times,
                np.zeros_like(production),
                production,
                color=COLORS[0],
                hatch="///",
                edgecolor="black",
                label=production_label,
            )
            ax.fill_between(
                times,
                np.zeros_like(production),
                production,
                color=COLORS[0],
                facecolor="none",
                edgecolor="white",
                linewidth=2,
            )
        ax.plot(times, production, lw=3, color=COLORS[2])
        ax.plot(times, all_values, lw=3, color=COLORS[3])

        ax.plot(times[-2], all_values[-2], "o", color=COLORS[3], ms=6, zorder=6)
        ax.set_xlim(0, stop * 1.045)
        ax.set_ylim(0, 11200)
        ax.set_xticks(np.arange(0, 10.1, 2))
        ax.set_yticks([0, 2500, 5000, 7500, 10000])
        ax.legend(frameon=False, loc="upper left", handlelength=1.8, fontsize=14)
        ax.set_ylabel(
            "Cumulative\nDFT labels\n(" + ("Single-source" if method == "SS" else "Δ-tilting") + ")"
        )
        if method == "Delta":
            ax.set_xlabel("Elapsed DFT service time (h), 1,2-BDO, group 1, batch 1")
        labels = [
            "Calibration\n(256)",
            "Validation\n(512)",
            "512 production\npoints",
            rf"$n^\ast={stops[2] - 768}$",
        ]
        locs = [(0.46, 3080), (1.67, 4700), (2.98, 3440), (9.45, 10100) if method == "SS" else (4.68, 4800)]
        for label, index, pt in zip(labels, [*stops[:2], 1280, stops[-1]], locs):
            ax.annotate(
                label,
                xy=(times[np.searchsorted(all_values, index)], index),
                xytext=pt,
                ha="center",
                va="bottom",
                fontsize=14,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "#222222",
                    "lw": 1.2,
                    "shrinkA": 2,
                    "shrinkB": 1,
                    "mutation_scale": 13,
                },
            )
    fig.tight_layout(pad=2)

    save(fig, "fig.S3", scale=190 / (14 * 25.4))
