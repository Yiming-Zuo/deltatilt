import numpy as np
from matplotlib.patches import Rectangle
from .common import (
    BLUE,
    GRAY,
    INK,
    RED,
    at,
    axat,
    frame,
    line,
    page,
    patch,
    save,
    table,
    title,
    topkey,
    vals,
)


def mechanisms():
    lookup = {
        (r["system"], int(r["r"]), int(r["weak_width"])): r
        for r in table("mechanism")
        if int(r["weak_width"]) in (96, 32)
    }
    assert len(lookup) == 8
    return [lookup[m, r, w] for m in ("aspirin", "3bpa") for r in [1, 4] for w in [96, 32]]


def regime_matrix(f, rows):
    offset = 9.0
    a = axat(f, 29.1 + offset, 17, 38.4, 49)
    a.set(ylim=(8, 0), xlim=(0, 3), xticks=[])
    a.spines[:].set_visible(False)
    a.set_yticks(np.arange(8) + 0.5, ["128/96", "128/32"] * 4)
    a.tick_params(axis="y", length=0, pad=3.6, labelsize=7.45)
    for i, name in enumerate(("Aspirin", "3BPA")):
        at(f, 3.6 + offset, 17 + (i + 0.5) * 24.5, name, rotation=90, ha="center", fontsize=8.6)
    for i, r in enumerate([1, 4, 1, 4]):
        at(f, 11 + offset, 17 + (i + 0.5) * 12.25, f"$r={r}$", ha="center", fontsize=7.6)
    colors = {"P": "#F7C2B9", "S": "#FBE3A3", "F": "#BFD9F0", "U": "#E4E5E9"}
    keys = [
        ("Capacity\nonly", "noise_ignored_regime"),
        ("With\nnoise", "predicted_regime"),
        ("Test", "test_regime"),
    ]
    for k, (head, key) in enumerate(keys):
        a.text(
            k + 0.5,
            -0.79,
            head,
            fontsize=7.7,
            linespacing=1.08,
            ha="center",
            va="center",
        )
        for i, row in enumerate(rows):
            code = row[key]
            a.add_patch(Rectangle((k, i), 1, 1, fc=colors[code], ec="white", lw=0.9))
            a.text(k + 0.5, i + 0.5, code, fontsize=8.1, ha="center", va="center", color=INK)
        if k < 2:
            hits = sum(row[key] == row["test_regime"] for row in rows)
            a.text(
                k + 0.5,
                8.66,
                f"{hits}/{len(rows)}",
                ha="center",
                va="center",
                fontsize=8.25,
                fontweight="bold",
                color=BLUE,
            )
    a.text(-0.1, 8.66, "Correct", ha="right", va="center", fontsize=7.8)
    for j in (2, 4, 6):
        a.axhline(j, c="white", lw=2.5 if j == 4 else 1.5)
    topkey(
        f,
        [
            patch(colors[c], c + "  " + lab)
            for c, lab in [
                ("P", "Past weak model"),
                ("S", "Shrinkage"),
                ("F", "Forward"),
                ("U", "Undecided"),
            ]
        ],
        46.8,
        77,
        sz=7.05,
        columnspacing=0.95,
        handlelength=0.95,
        handletextpad=0.32,
    )


def draw():
    f = page(81, 181)
    title(f, 1, 4, "a", "Correction regimes")
    rows = mechanisms()
    title(f, 97, 4, "b", "Effect of replica averaging")
    p = axat(f, 109, 17, 68, 49)
    frame(p)
    p.set(ylim=(0, 0.212), yticks=np.arange(5) * 0.05, ylabel="Measured corrective fraction")
    p.grid(axis="y", lw=0.48, color="#D3DAE0")
    regime_matrix(f, rows)
    p.set(xlim=(-0.405, 1.405), xticks=[0, 1], xticklabels=["1", "4"])
    p.grid(axis="x", color="#DEE4E9", lw=0.5)
    topkey(
        f,
        [
            line(BLUE, "Aspirin", "o", ""),
            line(RED, "3BPA", "s", ""),
            line(INK, "Near", "", "-"),
            line(INK, "Far", "", "--"),
        ],
        143,
        11,
        sz=7.65,
        columnspacing=1.4,
        handlelength=1.6,
    )
    for j, w in enumerate([96, 32]):
        for side in [0, 1]:
            pair = [r for r in rows if int(r["weak_width"]) == w and int(r["r"]) == [1, 4][side]]
            lo, hi = sorted(vals(pair, "test_oracle_fraction"))
            sign = 2 * side - 1
            a, b = side + 0.046 * sign, side + 0.072 * sign
            p.plot([a, b, b, a], [lo, lo, hi, hi], color=GRAY, lw=0.66)
            p.text(
                side + sign * 0.103,
                (hi + lo) / 2,
                "128/" + str(w),
                color=INK,
                fontsize=7.4,
                ha="left" if side else "right",
                va="center",
            )
    for i, (system, name, color, marker) in enumerate(
        [("aspirin", "Aspirin", BLUE, "o"), ("3bpa", "3BPA", RED, "s")]
    ):
        for j, w in enumerate([96, 32]):
            rr = [r for r in rows if r["system"] == system and int(r["weak_width"]) == w]
            assert [int(r["r"]) for r in rr] == [1, 4]
            y = vals(rr, "test_oracle_fraction")
            err = np.vstack(
                [y - vals(rr, "test_oracle_fraction_lo"), vals(rr, "test_oracle_fraction_hi") - y]
            )
            x = [0, 1]
            p.plot(x, y, ls="--" if j else "-", color=color, lw=1.5)
            p.plot(x, y, marker, color=color, ms=4.6, zorder=4)
            p.errorbar(
                x,
                y,
                yerr=err,
                fmt="none",
                capsize=2.9,
                capthick=0.8,
                ecolor=color,
                elinewidth=0.85,
                zorder=3,
            )
    at(f, 143, 77, r"Replicas averaged, $r$", fontsize=8.15, ha="center")
    save(f, "fig.6")
