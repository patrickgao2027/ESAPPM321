"""
Poster graphic describing the 16S data (averaged table): samples and patients by age band,
and infection state mix by age.

    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python analysis/poster_data_overview.py
Output: <RESULTS>/poster_option2/fig0_data_overview.png
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fit_utils import RESULTS, load_data  # noqa: E402

BANDS = [0, 1, 6, 12, 18, 25, 35, 100]
LABELS = ["<1", "1–6", "6–12", "12–18", "18–25", "25–35", "35+"]
C = {"SA": "#eb6834", "PA": "#2a78d6", "both": "#1baf7a", "none": "#c9c7c0"}
INK2, GRID, SURF = "#000000", "#d4d4d4", "#ffffff"
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000", "axes.edgecolor": "#000000", "xtick.labelsize": 18, "ytick.labelsize": 17, "axes.linewidth": 1.3})


def style(ax):
    """Shared plot styling (background, grid, no top/right axis lines)."""
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    """Count samples and patients per age band and the share of each infection state; draw the figure."""
    df = load_data()
    df["band"] = pd.cut(df.age_years, BANDS, right=False, labels=LABELS)
    df["pid"] = df.dataset + "|" + df.subject.astype(str)
    g = df.groupby("band", observed=False)
    n = g.size()
    pts = g.pid.nunique()
    x = np.arange(len(LABELS))

    fig, axes = plt.subplots(1, 2, figsize=(18.5, 8.2), facecolor=SURF)
    # A: samples per band, stacked by state
    ax = axes[0]
    style(ax)
    bottom = np.zeros(len(LABELS))
    for st, lab in (("SA", "SA only"), ("both", "both"), ("PA", "PA only"), ("none", "neither")):
        v = df[df.state == st].groupby("band", observed=False).size().reindex(LABELS).fillna(0).to_numpy()
        ax.bar(x, v, bottom=bottom, color=C[st], label=lab, width=0.75)
        bottom += v
    for i in range(len(LABELS)):
        ax.text(x[i], bottom[i] + 14, f"{int(n.iloc[i])}\n({int(pts.iloc[i])} pts)", ha="center", fontsize=15,
                color=INK2)
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.set_xlabel("Age (years)", color=INK2, fontsize=20)
    ax.set_ylabel("Samples", color=INK2, fontsize=20)
    ax.set_title("A  Samples by age and infection state", loc="left", fontweight="bold", fontsize=22)
    ax.legend(frameon=False, fontsize=16)

    # B: state share per band
    ax = axes[1]
    style(ax)
    share = pd.crosstab(df.band, df.state, normalize="index").reindex(LABELS) * 100
    bottom = np.zeros(len(LABELS))
    for st in ("SA", "both", "PA", "none"):
        v = share.get(st, pd.Series(0, index=LABELS)).fillna(0).to_numpy()
        ax.bar(x, v, bottom=bottom, color=C[st], width=0.75)
        for i in range(len(LABELS)):
            if v[i] >= 8:
                ax.text(x[i], bottom[i] + v[i] / 2, f"{v[i]:.0f}%", ha="center", va="center", fontsize=15, fontweight="bold",
                        color="white" if st != "none" else INK2)
        bottom += v
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Age (years)", color=INK2, fontsize=20)
    ax.set_ylabel("% of samples", color=INK2, fontsize=20)
    ax.set_title("B  Infection state mix by age", loc="left", fontweight="bold", fontsize=22)

    fig.suptitle(f"16S data: {len(df):,} samples from {df.pid.nunique()} patients in {df.dataset.nunique()} datasets\n"
                 "(samples from the same patient on the same day averaged into one; "
                 "present = relative abundance > 0.01)", x=0.01, y=0.995, ha="left", fontsize=17, color="#000000")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.subplots_adjust(top=0.865)
    out = os.path.join(RESULTS, "poster_option2", "fig0_data_overview.png")
    fig.savefig(out, dpi=300, facecolor=SURF)
    print(n.to_string(), "\n", share.round(0).to_string(), "\nSaved", out)


if __name__ == "__main__":
    main()
