"""
make_figures.py  --  report figures from the KIBA audit output.

Run from the directory holding audit_out/ (i.e. ~/Documents/FYP):

    pip install matplotlib
    python make_figures.py --audit-dir audit_out --out figures

Produces PNG (for slides) and PDF (for LaTeX) of:

  fig1_affinity_distribution   where the KIBA scores sit, and what the
                               strong/weak thresholds and the dead zone
                               actually cut
  fig2_coverage                measurements per target and per drug --
                               the justification for within-target pairing
  fig3_threshold_sweep         how violently the weak/strong split moves
                               with the threshold
  fig4_false_negative_risk     per-target strong-binder rate; the tail
                               above 0.5 is where naive negatives break

Each figure is a single series, so no legend and no categorical palette:
one accent hue for the data, grey for reference lines, recessive grid.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ACCENT = "#3A6EA5"      # data
RULE = "#444444"        # reference lines
SHADE = "#C8C8C8"       # dead zone
GRID = "#DDDDDD"


def style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    })


def save(fig, outdir, name):
    for ext in ("png", "pdf"):
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path)
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def read(audit_dir, name):
    path = os.path.join(audit_dir, name)
    if not os.path.exists(path):
        print(f"  missing {path} -- skipping the figure that needs it")
        return None
    return pd.read_csv(path)


# ----------------------------------------------------------------------

def fig_affinity(audit_dir, outdir, strong, weak):
    df = read(audit_dir, "affinity_values.csv")
    if df is None:
        return
    v = df["affinity"].to_numpy()

    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.9)
    counts, edges = np.histogram(v, bins=110, range=(lo, hi))
    centres = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]

    # Encode the dead zone in the bars themselves. Shading over them hides
    # the data; colouring them says "these are the pairs we throw away".
    in_dead = (centres > weak) & (centres < strong)
    colors = np.where(in_dead, SHADE, ACCENT)

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.set_axisbelow(True)
    ax.bar(centres, counts, width=width, color=colors, edgecolor="none")

    top = counts.max()
    ax.set_ylim(0, top * 1.16)          # headroom for the threshold labels

    # threshold rules and their labels live in the headroom, above the data
    # both labels to the RIGHT of their rule, so neither clips the y axis
    for x, label in ((weak, f"weak ≤ {weak}"),
                     (strong, f"strong ≥ {strong}")):
        ax.axvline(x, color=RULE, lw=1.1, ls="--", zorder=4)
        ax.text(x + 0.05, top * 1.09, label, ha="left", va="center",
                fontsize=9, color=RULE, zorder=5)

    # the discarded count sits inside the grey band it describes
    n_dead = int(((v > weak) & (v < strong)).sum())
    ax.annotate(f"{n_dead:,} discarded\nby the margin\n"
                f"({n_dead / len(v):.0%} of measured)",
                xy=((weak + strong) / 2, top * 0.46),
                ha="center", va="center", fontsize=8.5, color="#333333",
                bbox=dict(boxstyle="round,pad=0.4", fc="white",
                          ec=GRID, lw=0.8), zorder=5)

    ax.set_xlabel("KIBA score (higher = stronger binding)")
    ax.set_ylabel("measured pairs")
    ax.set_title(f"KIBA affinity distribution  (n = {len(v):,}, "
                 f"mean {v.mean():.2f}, sd {v.std():.2f})")
    ax.set_xlim(lo, hi)
    save(fig, outdir, "fig1_affinity_distribution")


def fig_coverage(audit_dir, outdir):
    t = read(audit_dir, "per_target_coverage.csv")
    d = read(audit_dir, "per_drug_coverage.csv")
    if t is None or d is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, df, what, other in (
            (axes[0], t, "target", "drugs"),
            (axes[1], d, "drug", "targets")):
        counts = df["n_measured"].to_numpy()
        ax.set_axisbelow(True)
        ax.hist(counts, bins=40, color=ACCENT, edgecolor="none")
        med = np.median(counts)
        ax.axvline(med, color=RULE, lw=1.1, ls="--")
        ax.annotate(f"median {med:.0f}", xy=(med, ax.get_ylim()[1] * 0.9),
                    xytext=(5, 0), textcoords="offset points",
                    fontsize=9, color=RULE, va="top")
        ax.set_xlabel(f"{other} measured per {what}")
        ax.set_ylabel(f"{what}s")
        ax.set_title(f"min {counts.min():,}  ·  max {counts.max():,}")

    fig.suptitle("Measurement coverage: every target has enough drugs "
                 "to rank within it", y=1.02, fontsize=11)
    save(fig, outdir, "fig2_coverage")


def fig_threshold(audit_dir, outdir):
    df = read(audit_dir, "threshold_sweep.csv")
    if df is None:
        return
    df = df.sort_values("threshold")

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.set_axisbelow(True)
    ax.plot(df["threshold"], df["pct_weak"] * 100,
            color=ACCENT, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5)

    for _, r in df.iterrows():
        ax.annotate(f"{r['pct_weak']*100:.0f}%",
                    xy=(r["threshold"], r["pct_weak"] * 100),
                    xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8.5, color="#333333")

    ax.set_xlabel("binding threshold")
    ax.set_ylabel("measured pairs classed weak (%)")
    ax.set_title("A one-unit shift in threshold moves the split by ~70 points")
    ax.set_ylim(-5, 108)
    save(fig, outdir, "fig3_threshold_sweep")


def fig_false_negatives(audit_dir, outdir, cut=0.5):
    df = read(audit_dir, "per_target_strong_rate.csv")
    if df is None:
        return
    rate = df["strong_rate"].to_numpy()
    rate = rate[np.isfinite(rate)]

    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.set_axisbelow(True)
    ax.hist(rate, bins=40, color=ACCENT, edgecolor="none")
    ax.axvline(cut, color=RULE, lw=1.1, ls="--")

    n_above = int((rate > cut).sum())
    ax.annotate(f"{n_above} targets above {cut:.0%}\n"
                f"— where naive negatives\nare most often wrong",
                xy=(cut, ax.get_ylim()[1] * 0.75),
                xytext=(8, 0), textcoords="offset points",
                fontsize=9, color=RULE, va="center")

    ax.set_xlabel("fraction of measured drugs that bind the target strongly")
    ax.set_ylabel("targets")
    ax.set_title("False-negative risk is concentrated, not uniform")
    save(fig, outdir, "fig4_false_negative_risk")


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default="audit_out")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--strong", type=float, default=12.1)
    ap.add_argument("--weak", type=float, default=11.2)
    args = ap.parse_args()

    if not os.path.isdir(args.audit_dir):
        sys.exit(f"no such directory: {args.audit_dir}\n"
                 f"run kiba_audit.py first, or pass --audit-dir")

    os.makedirs(args.out, exist_ok=True)
    style()

    print(f"reading {args.audit_dir}/, writing {args.out}/")
    fig_affinity(args.audit_dir, args.out, args.strong, args.weak)
    fig_coverage(args.audit_dir, args.out)
    fig_threshold(args.audit_dir, args.out)
    fig_false_negatives(args.audit_dir, args.out)
    print("done")


if __name__ == "__main__":
    main()
