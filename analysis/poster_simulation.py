"""
Poster version of the option 2 simulation figure: two panels (start ages 0.1 and 15 by default),
sized for a 48 x 36 in poster (12.5 x 9.5 in at 300 dpi, text 16-22 pt at that size).

Each panel: 78 simulated patients (S0, P0 on a 12 x 12 grid between 0.01 and 0.95 with
S0 + P0 <= 1) started at that age and run to 55 with K changing with age; the equilibrium S*(age),
P*(age) dashed; the equilibrium crossover (S* = P*) and the simulated crossover marked; the time
until every run is within 0.05 of the equilibrium shaded.

Parameters: results/<RESULTS>/age_groups/linear_K/params.json (r from the co-infected refit).

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python analysis/poster_simulation.py
    ... --start-ages 0.1 10 --width 19 --height 8
Output: <RESULTS>/poster_option2/fig4_poster_simulation.png
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fit_utils import RESULTS  # noqa: E402
from simulate_trajectories import equilibrium, load_params, simulate  # noqa: E402

C = {"S": "#e0622e", "P": "#1f6fd1"}
INK = "#000000"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": INK, "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.linewidth": 1.3})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-ages", type=float, nargs="+", default=[0.1, 15])
    ap.add_argument("--width", type=float, default=12.5)
    ap.add_argument("--height", type=float, default=9.5)
    ap.add_argument("--n-grid", type=int, default=12)
    args = ap.parse_args()

    p = load_params(2, "full")
    grid = np.linspace(0.01, 0.95, args.n_grid)
    fine = np.linspace(0, 55, 55001)
    ef = equilibrium(fine, p)
    d = ef[:, 1] - ef[:, 0]
    i = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
    eq_cross = float(fine[i[0] + 1]) if len(i) else np.nan
    ages = np.linspace(0, 55, 1101)
    eq = equilibrium(ages, p)

    fig, axes = plt.subplots(1, len(args.start_ages), figsize=(args.width, args.height), sharey=True,
                             facecolor="white")
    for ax, a0 in zip(np.atleast_1d(axes), args.start_ages):
        runs = []
        for S0 in grid:
            for P0 in grid:
                if S0 + P0 <= 1:
                    t, y = simulate(p, a0, S0, P0)
                    runs.append((t, y))
        # settling: first age after which every run stays within 0.05 of the equilibrium
        t0 = runs[0][0]
        e = equilibrium(t0, p)
        dev = np.max([np.maximum(np.abs(y[0] - e[:, 0]), np.abs(y[1] - e[:, 1])) for _t, y in runs], axis=0)
        bad = np.where(dev > 0.05)[0]
        settle = float(t0[bad[-1] + 1]) if len(bad) and bad[-1] + 1 < len(t0) else a0
        # simulated crossover: last S->P switch, median over runs that cross
        cx = []
        for t, y in runs:
            dd = y[1] - y[0]
            up = np.where((dd[:-1] <= 0) & (dd[1:] > 0))[0]
            if len(up) and dd[-1] > 0:
                cx.append(t[up[-1] + 1])
        sim_cross = float(np.median(cx)) if cx else np.nan

        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvspan(a0, settle, color="#d9d2f0", alpha=0.6, lw=0)
        for t, y in runs:
            ax.plot(t, y[0], color=C["S"], lw=0.8, alpha=0.35)
            ax.plot(t, y[1], color=C["P"], lw=0.8, alpha=0.35)
        m = ages >= a0
        ax.plot(ages[m], eq[m, 0], color=C["S"], lw=3.2, ls="--")
        ax.plot(ages[m], eq[m, 1], color=C["P"], lw=3.2, ls="--")
        ax.axvline(eq_cross, color=INK, lw=1.6, ls=":")
        txt = f"S* = P* at {eq_cross:.1f} y"
        if np.isfinite(sim_cross) and sim_cross > eq_cross + 0.5:
            ax.axvline(sim_cross, color=INK, lw=1.6)
            txt += f"\npatients cross\nat {sim_cross:.1f} y"
        xt = (sim_cross if np.isfinite(sim_cross) and sim_cross > eq_cross + 0.5 else eq_cross) + 0.8
        ax.text(xt, 0.95, txt, fontsize=15, va="top", color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))
        ax.text(a0 + 0.4, 0.04, f"settled\nby age {settle:.0f}", fontsize=14, color="#3d2a7a", va="bottom")
        ax.set_xlim(a0, 55)
        ax.set_ylim(0, 1)
        ax.set_title(f"Start at age {a0:g}", loc="left", fontsize=20, fontweight="bold")
        ax.set_xlabel("Age (years)", fontsize=18)
        ax.grid(color="#dddddd", lw=0.8)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel("Relative abundance", fontsize=18)
    h = [plt.Line2D([], [], color=C["S"], lw=2, alpha=0.7), plt.Line2D([], [], color=C["P"], lw=2, alpha=0.7),
         plt.Line2D([], [], color=C["S"], lw=3.2, ls="--"), plt.Line2D([], [], color=C["P"], lw=3.2, ls="--"),
         plt.Rectangle((0, 0), 1, 1, color="#d9d2f0")]
    fig.legend(h, ["S, 78 simulated patients", "P, 78 simulated patients", "S* (equilibrium)", "P* (equilibrium)",
                   "until all runs within 0.05 of equilibrium"],
               loc="lower center", ncol=3, fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    out = os.path.join(RESULTS, "poster_option2", "fig4_poster_simulation.png")
    fig.savefig(out, dpi=300, facecolor="white")
    print(f"equilibrium crossover {eq_cross:.2f}; saved {out}")


if __name__ == "__main__":
    main()
