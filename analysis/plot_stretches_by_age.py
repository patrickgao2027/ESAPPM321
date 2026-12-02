"""
Plot the fit inputs by age class: PA-only stretches (r_p input), SA-only stretches (r_s input)
and co-infected trajectories (alpha input, "coinfected" mode = only state == "both" samples).

Each stretch / trajectory is assigned to the age class of its FIRST sample:
infant < 1, child 1-18, adult >= 18.

Outputs (results/figures/stretches/):
    stretches_by_age.png        time since stretch start on x (shapes comparable)
    stretches_by_age_abs.png    patient age on x
    stretches_by_age.csv        one row per stretch / trajectory

Usage (from the CF_Math folder):
    python analysis/plot_stretches_by_age.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fit_utils import RESULTS, SUBJECT_KEY, load_data, single_species_stretches  # noqa: E402

OUT = os.path.join(RESULTS, "figures", "stretches")
C = {"PA": "#2a78d6", "SA": "#eb6834"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"
CLASSES = ["infant (<1)", "child (1-18)", "adult (18+)"]


def age_class(a):
    return CLASSES[0] if a < 1 else CLASSES[1] if a < 18 else CLASSES[2]


def coinfected(df, min_samples=3):
    out = []
    for (ds, subj), g in df.groupby(SUBJECT_KEY, sort=False):
        g = g[g.state == "both"]
        if len(g) >= min_samples:
            out.append({"dataset": ds, "subject": subj, "t": g.age_years.to_numpy(),
                        "S": g.S.to_numpy(), "P": g.P.to_numpy()})
    return out


def collect(df):
    rows = {"PA": [], "SA": [], "both": []}
    for sp in ("PA", "SA"):
        rows[sp] = [s for s in single_species_stretches(df, sp, 3) if np.ptp(s["t"]) > 0]
    rows["both"] = coinfected(df)
    return rows


def style(ax):
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.02, 1.02)


def draw(rows, absolute, path):
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), facecolor=SURF, sharey=True)
    titles = {"PA": "PA-only stretches", "SA": "SA-only stretches", "both": "Co-infected trajectories"}
    for i, kind in enumerate(("PA", "SA", "both")):
        for j, cls in enumerate(CLASSES):
            ax = axes[i, j]
            style(ax)
            items = [s for s in rows[kind] if age_class(s["t"][0]) == cls]
            for s in items:
                x = s["t"] if absolute else s["t"] - s["t"][0]
                if kind == "both":
                    ax.plot(x, s["S"], "-o", color=C["SA"], ms=2.5, lw=1, alpha=0.6)
                    ax.plot(x, s["P"], "-o", color=C["PA"], ms=2.5, lw=1, alpha=0.6)
                else:
                    ax.plot(x, s["N"], "-o", color=C[kind], ms=2.5, lw=1, alpha=0.6)
            n_pat = len({(s["dataset"], s["subject"]) for s in items})
            n_smp = sum(len(s["t"]) for s in items)
            ax.set_title(f"{titles[kind]}, {cls}\n{len(items)} stretches, {n_pat} patients, {n_smp} samples",
                         loc="left", fontsize=10, fontweight="bold")
            if i == 2:
                ax.set_xlabel("Age (years)" if absolute else "Years since stretch start", color=INK2)
            if j == 0:
                ax.set_ylabel("Relative abundance", color=INK2)
    axes[2, 0].plot([], [], color=C["SA"], label="S (SA)")
    axes[2, 0].plot([], [], color=C["PA"], label="P (PA)")
    axes[2, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)


def main():
    df = load_data()
    rows = collect(df)
    os.makedirs(OUT, exist_ok=True)
    draw(rows, False, os.path.join(OUT, "stretches_by_age.png"))
    draw(rows, True, os.path.join(OUT, "stretches_by_age_abs.png"))

    table = []
    for kind, items in rows.items():
        for s in items:
            rec = {"kind": {"PA": "PA-only", "SA": "SA-only", "both": "co-infected"}[kind],
                   "age_class": age_class(s["t"][0]), "dataset": s["dataset"], "subject": s["subject"],
                   "n_samples": len(s["t"]), "age_start": s["t"][0], "age_end": s["t"][-1],
                   "span_years": s["t"][-1] - s["t"][0]}
            if kind == "both":
                rec.update(S_start=s["S"][0], S_end=s["S"][-1], P_start=s["P"][0], P_end=s["P"][-1])
            else:
                rec.update(N_start=s["N"][0], N_end=s["N"][-1], N_max=s["N"].max())
            table.append(rec)
    t = pd.DataFrame(table)
    t.to_csv(os.path.join(OUT, "stretches_by_age.csv"), index=False)
    summ = t.groupby(["kind", "age_class"]).agg(n=("n_samples", "size"), patients=("subject", "nunique"),
                                                samples=("n_samples", "sum"),
                                                median_span_yr=("span_years", "median"))
    print(summ.to_string())
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
