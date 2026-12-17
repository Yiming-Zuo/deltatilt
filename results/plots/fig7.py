import numpy as np
import matplotlib as mpl
from matplotlib.ticker import NullLocator
from .common import (
    BLUE,
    CORAL,
    F,
    GRAY,
    GREEN,
    INK,
    MAGENTA,
    MOLS,
    NAMES,
    RED,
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
    zero,
)


def draw():
    c1 = table("transfer")
    nom = {r["molecule"]: r for r in c1}
    nom = [nom[k] for k in MOLS]
    for row in nom:
        row["raw_J_uncorrected"] = float(row["raw_Q_uncorrected"]) + float(row["raw_T_uncorrected"])
    c1 = table("sweep")
    f = page(111, 182)
    title(f, 1, 4, "a", "Sampling transfer")
    title(f, 94, 4, "b", r"Seed pairing at steps $w=0, \pm 0.5$")
    title(f, 1, 59, "c", "Shared error on DEG")
    title(f, 94, 59, "d", "Four cross-seed pairs")
    ax = axat(f, 13, 16, 69.2, 31.8)
    x = np.arange(4)
    items = [
        ("uncorrected", "Uncorrected", "#AFB4BC"),
        ("zero_dft", "Predicted", BLUE),
        ("dft512_validated", "Validated", GREEN),
    ]
    topkey(
        f,
        [patch(c, label) for _, label, c in items],
        48,
        10.8,
        3,
        7.65,
        handlelength=1.15,
    )
    for j, (key, _, col) in enumerate(items):
        q = vals(nom, "raw_Q_" + key) / vals(nom, "raw_J_uncorrected")
        t = vals(nom, "raw_T_" + key) / vals(nom, "raw_J_uncorrected")
        xx = x + (j - 1) * 0.256
        ax.bar(xx, q, width=0.235, color=col)
        ax.bar(
            xx,
            t,
            width=0.235,
            bottom=q,
            hatch="////",
            color=mpl.colors.to_rgba(col, 0.55),
            linewidth=0.4,
            edgecolor=col,
        )
    zero(ax, 1)
    ax.set(xticks=x, ylim=(0, 2.55), yticks=[0, 1, 2], ylabel=r"$J(w)/J(0)$")
    ax.set_xticklabels(NAMES, fontsize=7.85)
    peak = (F(nom[-1]["raw_Q_zero_dft"]) + F(nom[-1]["raw_T_zero_dft"])) / nom[-1]["raw_J_uncorrected"]
    ax.text(3, peak + 0.055, f"{peak:.3f}", ha="center", va="bottom", fontsize=7.4, color=BLUE)
    b = axat(f, 13, 72, 69.2, 26.9)
    for key, metric, col, mark, ls in [
        ("aligned", "predicted_ratio", RED, "o", "-"),
        ("fixed_proxy", "predicted_ratio", MAGENTA, "D", ":"),
        ("orthogonal", "predicted_ratio", BLUE, "s", "--"),
        ("aligned", "validated_ratio", GREEN, "^", "-"),
    ]:
        rr = sorted([r for r in c1 if r["scenario"] == key], key=lambda x: F(x["stress_scale"]))
        if len(rr) < 2:
            raise ValueError(f"Incomplete {key} sweep")
        xs = vals(rr, "common_residual_rms_kcal_mol")
        ys = vals(rr, metric)
        if key == "orthogonal" and xs.min() > 0:
            baseline = next(r for r in c1 if r["scenario"] == "aligned" and F(r["stress_scale"]) == 0)
            xs = np.r_[0, xs]
            ys = np.r_[F(baseline[metric]), ys]
        b.plot(xs, ys, ls=ls, marker=mark, c=col, lw=1.4, ms=3.6, mec="white", mew=0.42)
    b.set(
        yscale="log",
        xlim=(-0.04, 0.96),
        ylim=(0.34, 4.8),
        xticks=[0, 0.2, 0.4, 0.6, 0.8],
        yticks=[0.4, 0.7, 1, 2, 4],
    )
    b.set_yticklabels(["0.4", "0.7", "1", "2", "4"])
    b.yaxis.set_minor_locator(NullLocator())
    zero(b, 1)
    b.set_ylabel(r"DEG $J(w)/J(0)$", fontsize=7.9)
    b.set_xlabel(r"Shared error RMS (kcal/mol)", fontsize=7.5)
    topkey(
        f,
        [
            line(RED, "Aligned"),
            line(MAGENTA, "Fixed proxy", "D", ":"),
            line(BLUE, "Orthogonal", "s", "--"),
            line(GREEN, "Validated", "^"),
        ],
        46.25,
        65.8,
        4,
        7.1,
        handlelength=1.25,
        columnspacing=0.88,
    )
    data = {(r["molecule"], r["treatment"]): r for r in table("pairing")}
    series = [("matched_r1", BLUE, "o", "Seed-matched"), ("cross_seed_r1", CORAL, "s", "Cross-seed")]

    topkey(
        f,
        [line(c, label, m, ms=4) for _, c, m, label in series],
        140,
        10.8,
        sz=7.65,
        columnspacing=2,
    )
    for i, mol in enumerate(MOLS):
        p = axat(f, 106 + 17.8 * i, 16, 16.6, 27.4)
        frame(p)
        p.set(
            ylim=(0.65, 2.03),
            xlim=(-0.65, 0.65),
            yticks=[0.75, 1, 1.25, 1.5, 1.75, 2],
            xticks=[-0.5, 0, 0.5],
            xticklabels=["−½", "0", "+½"],
        )
        p.tick_params(axis="x", length=0, pad=2.4, labelsize=7.2)
        p.tick_params(axis="y", labelleft=i == 0)
        if not i:
            p.set_ylabel(r"$J(w)/J(0)$")
        p.axhline(1, c=GRAY, lw=0.7, ls=(0, (3, 2)))
        for method, c, m, label in series:
            row = data[mol, method]
            y = [
                float(row[k]) / float(row["J_uncorrected"])
                for k in ("J_at_w_minus05", "J_uncorrected", "J_at_w_plus05")
            ]
            p.plot(
                [-0.5, 0, 0.5],
                y,
                color=c,
                marker=m,
                markevery=[0, 2],
                ms=4.6,
                mew=0.5,
                mec="white",
                lw=1.35,
            )
        p.plot(0, 1, "o", mec=INK, mew=0.7, mfc="white", ms=3.35)
        p.set_xlabel(NAMES[i], labelpad=1.7, fontsize=7.7)
    d = axat(f, 106, 72, 70, 26.9)
    rows = [data[m, "cross_seed_r4"] for m in MOLS]
    zero(d)
    for k, col, field, label in [
        (0, BLUE, "w_predicted", "Predicted"),
        (1, CORAL, "w_measured_oracle_J", "Optimal"),
    ]:
        val = vals(rows, field)
        d.bar(x + (k - 0.5) * 0.326, val, width=0.31, color=col, label=label)
    d.set(
        ylim=(-0.435, 0.93),
        yticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8],
        xticks=x,
        xticklabels=NAMES,
        ylabel=r"Step $w$",
    )
    d.text(
        3.163,
        val[3] - 0.038,
        f"{val[3]:.3f}".replace("-", "−"),
        va="top",
        ha="center",
        fontsize=7.35,
        color=RED,
    )
    d.tick_params(axis="x", length=0, pad=5)
    topkey(f, d.get_legend_handles_labels()[0], 140, 65.8, sz=7.65, columnspacing=2.3)
    save(f, "fig.bridge")
