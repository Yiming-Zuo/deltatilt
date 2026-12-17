"""Shared styling and rendering for the manuscript result figures."""

import io
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FONT = "Helvetica"
OUT = None
INPUTS = {}


def table(name):
    return INPUTS[name]


MOLS = ["F1", "F2", "F3", "F4"]
NAMES = ["1,2-BDO", "MMEA", "MMP", "DEG"]
BLUE, AZURE, INK = "#0F4D92", "#3775BA", "#152636"
RED, ROSE, CORAL = "#B3403C", "#F6DAD8", "#D4685F"
TEAL, CYAN, GREEN = "#08796D", "#AFE6E6", "#6CA66A"
GOLD, MAGENTA = "#E3A624", "#9A4D8E"
GRAY, LIGHT = "#686F76", "#D4D7DB"
F = float


def vals(rows, key):
    return np.array([float(r[key]) for r in rows])


def init():
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.0,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.labelpad": 3.5,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "legend.handlelength": 1.65,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 1.25,
            "legend.labelspacing": 0.32,
            "legend.borderaxespad": 0.3,
            "legend.borderpad": 0.2,
            "hatch.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "p8-jctc",
            "savefig.facecolor": "white",
            "text.color": "#14191D",
            "axes.labelcolor": "#14191D",
            "axes.edgecolor": "#14191D",
            "axes.unicode_minus": True,
        }
    )


def page(height, width=177):
    init()
    return plt.figure(figsize=(width / 25.4, height / 25.4))


def axat(fig, x, y, w, h):
    """Physical mm from left, top."""
    W, H = fig.get_size_inches() * 25.4
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def at(fig, x, y, label, **kw):
    W, H = fig.get_size_inches() * 25.4
    return fig.text(x / W, 1 - y / H, label, va="center", **kw)


def title(fig, x, y, letter, name, sz=9.15):
    at(fig, x, y, letter, fontsize=sz + 0.45, fontweight="bold")
    at(fig, x + 5, y, name, fontsize=sz)


def patch(color, label, ht="", edge="none"):
    return Patch(facecolor=color, label=label, hatch=ht, edgecolor=edge, lw=0.5 if ht else 0)


def line(c, label, marker="o", ls="-", open_=False, ms=4, lw=1.35):
    return Line2D(
        [], [], c=c, marker=marker, ls=ls, mfc="white" if open_ else c, mew=0.9, ms=ms, lw=lw, label=label
    )


def zero(ax, v=0):
    ax.axhline(v, color="#73787D", lw=0.75, ls=(0, (4, 3)), zorder=0.5)


def topkey(fig, hs, x, y, n=None, sz=7.8, **kwargs):
    W, H = fig.get_size_inches() * 25.4
    return fig.legend(
        handles=hs,
        loc="center",
        bbox_to_anchor=(x / W, 1 - y / H),
        ncol=n or len(hs),
        fontsize=sz,
        **kwargs,
    )


def save(fig, name, scale=1):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.get_tightbbox(renderer)
    w, h = fig.get_size_inches()
    if min(bounds.x0, bounds.y0, w - bounds.x1, h - bounds.y1) < -0.006:
        raise ValueError(f"{name}: artwork touches the canvas boundary")
    if OUT is None:
        plt.close(fig)
        return
    for fmt in ("pdf", "svg", "png"):
        p = OUT / f"{name}.{fmt}"
        p.parent.mkdir(parents=True, exist_ok=True)
        md = (
            {"CreationDate": None, "ModDate": None}
            if fmt == "pdf"
            else {"Date": None} if fmt == "svg" else {}
        )
        if fmt == "pdf" and scale != 1:
            from pypdf import PdfReader, PdfWriter

            stream = io.BytesIO()
            fig.savefig(stream, format=fmt, metadata=md)
            pdf = PdfReader(stream)
            pdf.pages[0].scale_by(scale)
            writer = PdfWriter()
            writer.add_page(pdf.pages[0])
            writer.write(p)
        elif fmt == "svg" and scale != 1:
            xml = io.StringIO()
            fig.savefig(xml, format=fmt, metadata=md)
            p.write_text(
                xml.getvalue().replace(
                    'width="1008pt" height="576pt"',
                    f'width="{scale * 1008:.6f}pt" height="{scale * 576:.6f}pt"',
                )
            )
        else:
            fig.savefig(p, format=fmt, dpi=600 * scale if fmt == "png" else 300, metadata=md)
    plt.close(fig)


def frame(ax, color="#465563"):
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(color)
        side.set_linewidth(0.6)
    ax.tick_params(direction="in", length=2.5, width=0.6, pad=4)
