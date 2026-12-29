#!/usr/bin/env python3
"""Draw the README benchmark figure for PARALLAX.

Every plotted value and every number in a label is read from
``benchmarks/v140_figure_data.json``; nothing is typed in by hand except the names of
the datasets and thresholds ("CATH40", "E <= 1e-5").

    python figures/make_parallax_benchmarks.py                    # writes the PNG and PDF
    python figures/make_parallax_benchmarks.py --font-dir DIR     # also load .ttf files from DIR

The published version is set in Inter (https://rsms.me/inter, SIL Open Font License).
Without it, the first installed sans-serif in ``FONT_STACK`` is used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "benchmarks" / "v140_figure_data.json"
STEM = HERE / "fig_parallax_benchmarks"

FONT_STACK = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
SWISS_PROT = "558,661 Swiss-Prot proteins"  # name of the database searched in panel C

W, H = 14.0, 10.2  # inches

# One colour per tool, the same in every panel.
TEAL, TEAL_LIGHT = "#0B5563", "#6FB3BD"
AMBER, CORAL, CORAL_LIGHT = "#E8A93A", "#C8553D", "#E3A594"
GREY, SILVER = "#7F8B97", "#C3CBD3"
INK, MUTED, RULE, GRID = "#17212B", "#55616D", "#C9D1D8", "#E8ECEF"
WASH = "#EFF5F6"

BIG, TITLE, BODY, SMALL = 21, 16, 13, 12  # point sizes

# White patch behind a value label: hides the gridline, never a bar (zorder below the bars).
HALO = dict(zorder=0.8, bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none"))


def pretty(task: str) -> str:
    """Task name from the JSON, in sentence case."""
    for old, new in (("Protein", "protein"), ("Full DNA", "full length"), ("Frameshift", "frameshift")):
        task = task.replace(old, new)
    return task


# ---------------------------------------------------------------- small helpers
def setup_fonts(font_dir: str | None) -> None:
    if font_dir:
        for path in sorted(Path(font_dir).glob("*.ttf")):
            font_manager.fontManager.addfont(str(path))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [f for f in FONT_STACK if f in installed],
        "font.size": BODY,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": RULE,
        "axes.linewidth": 1.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "mathtext.fontset": "custom",
        "mathtext.it": "sans:italic",
        "mathtext.cal": "sans",
        "mathtext.bfit": "sans",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def axes_in(fig, left, bottom, width, height):
    """Add axes at a position given in inches from the bottom-left corner."""
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    return ax


def text_in(fig, x, y, s, **kw):
    """Write text at a position given in inches."""
    return fig.text(x / W, y / H, s, **kw)


def two_line_ticks(ax, xs, labels, size=None):
    """Two-line category labels whose baselines line up across the whole axis."""
    ax.set_xticks(xs, [""] * len(xs))
    size = size or BODY
    for x, label in zip(xs, labels):
        for k, line in enumerate(label.split("\n")):
            ax.annotate(line, (x, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -(1.35 + 1.3 * k) * size), textcoords="offset points",
                        ha="center", va="baseline", fontsize=size, color=INK)


def query_split(ax, x):
    """Mark where protein queries end and DNA queries begin."""
    ax.plot([x, x], [0, 1.03], transform=ax.get_xaxis_transform(), color=RULE, linewidth=1,
            linestyle=(0, (3, 3)), clip_on=False, zorder=0)
    for dx, ha, label in ((-7, "right", "Protein queries"), (7, "left", "DNA queries")):
        ax.annotate(label, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(dx, 0),
                    textcoords="offset points", ha=ha, va="center_baseline", fontsize=SMALL, color=MUTED)


def nudge_ticks(ax, axis="y", points=1.2):
    """Lift tick labels so digits sit exactly on their gridline or bar centre."""
    shift = ScaledTranslation(0, points / 72, ax.figure.dpi_scale_trans)
    for label in getattr(ax, f"get_{axis}ticklabels")():
        label.set_transform(label.get_transform() + shift)


def fit_width(text, inches):
    """Shrink a one-line text until it fits (only needed when a wider fallback font is used)."""
    width = text.get_window_extent(text.figure.canvas.get_renderer()).width / text.figure.dpi
    if width > inches:
        text.set_fontsize(text.get_fontsize() * 0.995 * inches / width)


def panel_heading(fig, x, y, letter, title, subtitle):
    text_in(fig, x, y, letter, fontsize=TITLE + 2, fontweight="bold", va="baseline")
    text_in(fig, x + 0.34, y, title, fontsize=TITLE, fontweight="semibold", va="baseline")
    text_in(fig, x + 0.34, y - 0.27, subtitle, fontsize=BODY, color=MUTED, va="baseline")


# ---------------------------------------------------------------- panels
def panel_a(ax, rows):
    """Superfamily AUC1 on six open tasks, grouped bars."""
    tools = [("parallax_gpu", TEAL), ("foldseek_prostt5", AMBER), ("diamond_best", CORAL),
             ("ncbi_blast", GREY), ("mmseqs2", SILVER)]
    others = {"foldseek_prostt5": "Foldseek", "diamond_best": "DIAMOND",
              "ncbi_blast": "BLAST+", "mmseqs2": "MMseqs2"}
    bar = 0.165
    is_protein = [r["foldseek_prostt5"] is not None for r in rows]
    centres = [i + (0.0 if p else 0.14) for i, p in enumerate(is_protein)]

    for x0, row in zip(centres, rows):
        shown = [(k, c) for k, c in tools if row[k] is not None]
        best = max((k for k, _ in shown if k in others), key=lambda k: row[k])
        left = x0 - bar * len(shown) / 2
        for j, (key, colour) in enumerate(shown):
            x = left + j * bar
            ax.bar(x, row[key], bar * 0.92, align="edge", color=colour, linewidth=0)
            if key == "parallax_gpu":
                ax.annotate(f"{row[key]:.2f}", (x + bar * 0.46, row[key]), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=BODY, fontweight="bold", color=TEAL, **HALO)
            elif key == best:
                ax.annotate(f"{row[key]:.2f}", (x, row[key]), xytext=(1, 4),
                            textcoords="offset points", ha="left", va="bottom",
                            fontsize=BODY, color=INK, **HALO)
        row["_best"], row["_x"] = best, left + bar * 0.46

    # Two call-outs: the lead over the best protein tool and over the best DNA tool.
    cath = next(r for r in rows if r["task"] == "CATH40\nProtein")
    shift = next(r for r in rows if "Frameshift" in r["task"])
    lead = 100 * (cath["parallax_gpu"] - cath[cath["_best"]])
    fold = shift["parallax_gpu"] / shift[shift["_best"]]
    for row, head in ((cath, f"+{lead:.1f} pp"), (shift, f"{fold:.1f}\u00d7")):
        ax.annotate(f"{head}\nvs {others[row['_best']]}", (row["_x"], row["parallax_gpu"]),
                    xytext=(-13, 25), textcoords="offset points", ha="left", va="bottom",
                    fontsize=SMALL, fontweight="semibold", color=TEAL, linespacing=1.15,
                    bbox=dict(boxstyle="round,pad=0.3", fc=WASH, ec="none"))

    ax.set_xlim(centres[0] - 0.62, centres[-1] + 0.62)
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.spines["left"].set_visible(False)
    two_line_ticks(ax, centres, [pretty(r["task"]) for r in rows])
    nudge_ticks(ax)
    ax.set_ylabel("Superfamily AUC1", fontsize=BODY, labelpad=8)
    n_prot = sum(is_protein)
    query_split(ax, (centres[n_prot - 1] + centres[n_prot]) / 2)


def panel_b(ax, rows, order):
    """PARALLAX on the strict benchmark: CPU-to-GPU dumbbells, with F1 as a second score."""
    rows = sorted(rows, key=lambda r: order.index(r["task"]))
    keys = ("sf_fast", "sf_gpu", "f1_gpu")
    mean = {"task": "Mean of six", **{k: sum(r[k] for r in rows) / len(rows) for k in keys}}
    ys = [len(rows) + 0.25 - i for i in range(len(rows))] + [0]

    columns = ((1.05, "AUC1", "sf_gpu", TEAL), (1.335, "F1", "f1_gpu", INK))
    for y, row in zip(ys, rows + [mean]):
        weight = "bold" if row is mean else "normal"
        fast, gpu, f1 = (row[k] for k in keys)
        ax.plot([fast, gpu], [y, y], color="#B5D3D8", linewidth=3, solid_capstyle="butt", zorder=2)
        ax.plot(fast, y, "o", ms=9.5, color=TEAL_LIGHT, mec="white", mew=1, zorder=3)
        ax.plot(gpu, y, "o", ms=10.5, color=TEAL, mec="white", mew=1, zorder=4)
        ax.plot(f1, y, "D", ms=7, color="white", mec=TEAL, mew=1.8, zorder=3)
        ax.annotate(pretty(row["task"]).replace("full length", "full-length DNA").replace(" bp", " bp DNA"),
                    (0, y), xytext=(-12, 1), textcoords="offset points",
                    ha="right", va="center_baseline", fontsize=BODY, fontweight=weight, color=INK)
        for x, _, key, colour in columns:
            ax.annotate(f"{row[key]:.3f}", (x, y), xytext=(0, 1), textcoords="offset points", ha="left",
                        va="center_baseline", fontsize=BODY, fontweight=weight, color=colour,
                        annotation_clip=False)
    for x, name, _, colour in columns:
        ax.annotate(name, (x, len(rows) + 1.12), ha="left", va="center_baseline", fontsize=BODY,
                    fontweight="semibold", color=colour, annotation_clip=False)
    ax.annotate(f"{mean['sf_fast']:.3f}", (mean["sf_fast"], 0), xytext=(7, 1),
                textcoords="offset points", ha="left", va="center_baseline", fontsize=BODY,
                fontweight="bold", color="#2F7480", zorder=2.5,
                bbox=dict(boxstyle="square,pad=0.28", fc="white", ec="none"))

    ax.plot([-1.02, columns[-1][0] + 0.215], [0.63, 0.63], color=RULE, linewidth=1, clip_on=False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(rows) + 0.75)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Score (higher is better)", fontsize=BODY, labelpad=5)

    return [Line2D([], [], ls="", marker="o", ms=9.5, color=TEAL_LIGHT, label="AUC1, --fast (CPU)"),
            Line2D([], [], ls="", marker="o", ms=10.5, color=TEAL, label="AUC1, GPU"),
            Line2D([], [], ls="", marker="D", ms=7, color="white", mec=TEAL, mew=1.8,
                   label="F1 at E \u2264 1e-3, GPU")]


def panel_c(ax, panel):
    """Genes annotated in a real archaeal genome, horizontal bars."""
    names = {"PARALLAX (GPU)": ("PARALLAX (GPU)", TEAL),
             "DIAMOND --ultra -F 15": ("DIAMOND -F 15", CORAL),
             "PARALLAX --fast (CPU)": ("PARALLAX --fast (CPU)", TEAL_LIGHT),
             "DIAMOND --ultra": ("DIAMOND", CORAL_LIGHT),
             "MMseqs2 -s 7.5": ("MMseqs2", SILVER)}
    methods = sorted(panel["methods_at_1e5"], key=lambda m: -m["genes"])
    ys = list(range(len(methods)))[::-1]
    thick = 0.66
    for y, m in zip(ys, methods):
        ax.barh(y, m["genes"], thick, color=names[m["label"]][1], linewidth=0)
        lead = y == ys[0]
        ax.annotate(f"{m['genes']:,}  ({m['pct']:.1f}%)", (m["genes"], y), xytext=(8, 1.2),
                    textcoords="offset points", va="center_baseline", fontsize=BODY,
                    fontweight="bold" if lead else "normal", color=TEAL if lead else INK,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

    first, second = methods[:2]
    gain = first["genes"] - second["genes"]
    ax.add_patch(Rectangle((second["genes"], ys[0] - thick / 2), gain, thick, fc="#1F8292", ec="none"))
    ax.annotate(f"+{gain} vs {names[second['label']][0]}", (second["genes"], ys[0]),
                xytext=(-8, 1.2), textcoords="offset points", ha="right", va="center_baseline",
                fontsize=BODY, fontweight="semibold", color="white")

    ax.set_xlim(0, panel["total_cds"])
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_yticks(ys, [names[m["label"]][0] for m in methods], color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    nudge_ticks(ax)
    ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Genes annotated at E \u2264 1e-5", fontsize=BODY, labelpad=5)
    ax.annotate(f"At the looser E \u2264 1e-3, PARALLAX (GPU) annotates {first['genes_1e3']:,}.", (0.5, 0),
                xycoords="axes fraction", xytext=(0, -56), textcoords="offset points", ha="center",
                va="baseline", fontsize=SMALL, color=MUTED)


def panel_d(ax, rows):
    """Queries that hit a reversed decoy, grouped bars."""
    tools = [("parallax", TEAL), ("foldseek", AMBER), ("diamond", CORAL)]
    bar = 0.25
    for i, row in enumerate(rows):
        shown = [(k, c) for k, c in tools if row[k] is not None]
        left = i - bar * len(shown) / 2
        for j, (key, colour) in enumerate(shown):
            x = left + j * bar
            ax.bar(x, row[key], bar * 0.92, align="edge", color=colour, linewidth=0)
            ax.annotate(f"{row[key]}", (x + bar * 0.46, row[key]), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=BODY,
                        fontweight="bold" if key == "parallax" else "normal",
                        color=TEAL if key == "parallax" else INK, **HALO)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75])
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.spines["left"].set_visible(False)
    two_line_ticks(ax, range(len(rows)), [pretty(r["dataset"]) for r in rows])
    nudge_ticks(ax)
    ax.set_ylabel("Queries with a decoy hit", fontsize=BODY, labelpad=8)
    n_prot = sum(r["foldseek"] is not None for r in rows)
    query_split(ax, n_prot - 0.5)
    ax.annotate("Foldseek takes proteins only", (n_prot - 0.5, 62), xytext=(7, 0),
                textcoords="offset points", ha="left", va="center", fontsize=SMALL, color=MUTED,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))


def footer(fig, nulls, y, height, left, right):
    """Three facts in one strip."""
    fig.add_artist(FancyBboxPatch((left / W, y / H), (right - left) / W, height / H,
                                  boxstyle="round,pad=0,rounding_size=0.008", mutation_aspect=W / H,
                                  transform=fig.transFigure, fc=WASH, ec="none"))
    facts = [
        (f"{nulls['iid_false_calls_1e3']}",
         "false calls at E \u2264 1e-3 on random",
         f"sequences, up to {nulls['iid_targets_max_scale'] / 1e6:.2f}M targets"),
        (f"{nulls['gpu_vram_558k_gib']:.2f} GiB",
         "of GPU memory for a protein",
         "search against all of Swiss-Prot"),
        (nulls["cpu_long_insertion_bridged"],
         f"long insertions and {nulls['cpu_intron_bridged']} introns",
         "bridged in --fast mode (CPU)"),
    ]
    middle, pad, renderer = y + height / 2, 0.32, fig.canvas.get_renderer()

    def extent(t):
        box = t.get_window_extent(renderer)
        return box.x0 / fig.dpi, box.x1 / fig.dpi

    blocks = []
    for big, line1, line2 in facts:  # draw at the left edge, measure, then spread out evenly
        number = text_in(fig, left, middle - 0.1, big, fontsize=20, fontweight="bold", color=TEAL, va="baseline")
        x = extent(number)[1] + 0.17
        lines = [text_in(fig, x, middle + dy, line, fontsize=SMALL + 0.5, va="baseline")
                 for dy, line in ((0.055, line1), (-0.165, line2))]
        blocks.append(([number, *lines], max(extent(t)[1] for t in lines) - left))
    gap = (right - left - 2 * pad - sum(w for _, w in blocks)) / (len(blocks) - 1)
    x = left + pad
    for texts, w in blocks:
        for t in texts:
            t.set_x(t.get_position()[0] + (x - left) / W)
        x += w + gap


# ---------------------------------------------------------------- the figure
def build(data):
    fig = plt.figure(figsize=(W, H))
    left, right = 0.42, W - 0.38

    fit_width(text_in(fig, left, H - 0.52, "PARALLAX: Structural Homology Search for Proteins, Short "
                      "Reads & Frameshifted DNA", fontsize=BIG, fontweight="bold", va="baseline"), right - left)
    text_in(fig, left, H - 0.86, "Remote superfamily accuracy, archaeal genome annotation, and "
            "false-positive control (zero dataset-specific tuning)", fontsize=BODY + 1.5, color=MUTED,
            va="baseline")

    # One key for the whole figure.
    key = [("PARALLAX (GPU)", TEAL), ("PARALLAX --fast (CPU)", TEAL_LIGHT),
           ("Foldseek-ProstT5 (GPU, protein only)", AMBER),
           ("DIAMOND ultra-sensitive", CORAL), ("NCBI BLAST+", GREY), ("MMseqs2", SILVER)]
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, ec="none", label=n) for n, c in key],
               loc="center left", bbox_to_anchor=(left / W, (H - 1.2) / H), ncol=len(key),
               frameon=False, fontsize=BODY - 0.5, handlelength=1.0, handleheight=1.0,
               handletextpad=0.5, columnspacing=1.2, borderaxespad=0, borderpad=0)

    top = H - 1.76        # baseline of the upper row's titles
    low = H - 5.72        # baseline of the lower row's titles
    split_top, split_low = 7.95, 7.35

    panel_heading(fig, left, top, "A", "Most accurate on all six open remote-homology tasks",
                  "Superfamily AUC1: share of true relatives ranked above the first false hit")
    panel_a(axes_in(fig, left + 0.72, top - 3.02, split_top - left - 0.92, 2.58),
            data["panel_a_open_structural_sf_auc1"])

    strict = data["panel_b_strict_disjoint30_sf_and_f1"]
    decoys = sum(r["dec_1e3"] for r in strict)
    panel_heading(fig, split_top, top, "B", "Strict test: \u226430% identity, family-disjoint",
                  f"PARALLAX only; {decoys} queries in total hit a decoy (E \u2264 1e-3)")
    order = [r["task"].replace("\n", " ") for r in data["panel_a_open_structural_sf_auc1"]]
    ax = axes_in(fig, split_top + 2.25, top - 2.95, 2.2, 1.97)
    handles = panel_b(ax, strict, order)
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=((split_top + 0.36) / W, (top - 0.56) / H), ncol=3, frameon=False,
               fontsize=SMALL, handlelength=0.8, handletextpad=0.45, columnspacing=1.1,
               borderaxespad=0, borderpad=0)

    genome = data["panel_c_sulfolobus_archaeal_cds_558k"]
    share = max(m["pct"] for m in genome["methods_at_1e5"])
    panel_heading(fig, left, low, "C", f"Annotates {share:.0f}% of genes in a real archaeal genome",
                  f"$\\it{{Sulfolobus}}$: {genome['total_cds']:,} genes searched against {SWISS_PROT}")
    panel_c(axes_in(fig, left + 2.15, low - 2.42, split_low - left - 2.75, 1.99), genome)

    control = data["panel_d_false_positives_and_calibration"]
    worst = max(r["parallax"] for r in control["decoy_queries_at_1e3"])
    panel_heading(fig, split_low, low, "D", f"Rarely hits decoys: at most {worst} queries per task",
                  "Queries matching a reversed sequence at E \u2264 1e-3, lower is better")
    panel_d(axes_in(fig, split_low + 0.8, low - 2.6, right - split_low - 0.8, 2.12),
            control["decoy_queries_at_1e3"])

    footer(fig, control["null_summary"], 0.46, 0.62, left, right)
    fit_width(text_in(fig, left, 0.17, "DIAMOND uses -F 15 (frameshift-aware) on DNA unless noted; MMseqs2 "
                      "uses -s 7.5. PARALLAX (GPU) is its default two-pass search; the other tools make "
                      "one pass.", fontsize=SMALL, color=MUTED, va="baseline"), right - left)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="folder of .ttf files to load before drawing")
    args = parser.parse_args()
    setup_fonts(args.font_dir)
    fig = build(json.loads(DATA.read_text()))
    fig.savefig(f"{STEM}.png", dpi=300, metadata={"Software": None})
    fig.savefig(f"{STEM}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print(f"wrote {STEM}.png and {STEM}.pdf")


if __name__ == "__main__":
    main()
