"""
Poster phase portraits for option 2 (linear K(age), constant alphas, r from the co-infected refit).

K changes with age, so there is no single phase portrait. This draws the portrait with K frozen
at a few ages (default 1, 19 and 40 years) side by side: flow field, the two nullclines, the
coexistence point (stable node) and the S = P line, so the reader sees the equilibrium move from
the SA side to the PA side as the patient ages. The path the equilibrium takes over 0-55 years is
drawn faintly in every panel, and one simulated patient started at birth (S0 = P0 = 0.05) is
overlaid up to each panel's age.

Output: <RESULTS>/poster_option2/fig9_phase_portraits_by_age.png

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python analysis/poster_phase_portrait.py
    ... --ages 1 15 30 45
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
plt.rcParams.update({"text.color": "#000000", "axes.labelcolor": "#000000", "xtick.color": "#000000", "ytick.color": "#000000", "axes.edgecolor": "#000000", "xtick.labelsize": 17, "ytick.labelsize": 17, "axes.linewidth": 1.2})
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

from fit_utils import RESULTS  # noqa: E402

C = {"S": "#eb6834", "P": "#2a78d6"}
INK, INK2, GRID, SURF = "#000000", "#1a1a1a", "#bdbdbd", "#ffffff"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ages", type=float, nargs="+", default=[1, 19.1, 40])
    args = ap.parse_args()

    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    (s0, s1), (p0, p1) = j["K_linear"]["K_s"], j["K_linear"]["K_p"]
    r_s, r_p = j["r_s"], j["r_p"]
    a_sp, a_ps = j["alphas"]["constant_all_full"]["alpha_sp"], j["alphas"]["constant_all_full"]["alpha_ps"]
    Ks = lambda a: s0 + s1 * a
    Kp = lambda a: p0 + p1 * a

    def eq(a):
        d = 1 - a_sp * a_ps
        return (Ks(a) - a_sp * Kp(a)) / d, (Kp(a) - a_ps * Ks(a)) / d

    # one simulated patient from birth, K changing with age
    def rhs(t, y):
        S, P = max(y[0], 0), max(y[1], 0)
        return [r_s * S * (1 - (S + a_sp * P) / Ks(t)), r_p * P * (1 - (P + a_ps * S) / Kp(t))]
    sol = solve_ivp(rhs, (0.1, 55), [0.05, 0.05], t_eval=np.linspace(0.1, 55, 3000), method="LSODA", rtol=1e-7)

    ages_path = np.linspace(0, 55, 300)
    path = np.array([eq(a) for a in ages_path])
    lim = 0.8
    g = np.linspace(0.005, lim, 30)
    PP, SS = np.meshgrid(g, g)

    fig, axes = plt.subplots(1, len(args.ages), figsize=(6.4 * len(args.ages), 7.9), facecolor=SURF)
    for ax, age in zip(axes, args.ages):
        ax.set_facecolor(SURF)
        ks, kp = Ks(age), Kp(age)
        dS = r_s * SS * (1 - (SS + a_sp * PP) / ks)
        dP = r_p * PP * (1 - (PP + a_ps * SS) / kp)
        speed = np.hypot(dS, dP)
        ax.streamplot(PP, SS, dP, dS, color=speed, cmap=LinearSegmentedColormap.from_list("darkgreys", ["#9a9a9a", "#000000"]), density=1.1, linewidth=0.9, arrowsize=1.0)
        x = np.linspace(0, lim, 50)
        ax.plot(x, ks - a_sp * x, color=C["S"], lw=3.2, label="SA nullcline (dS/dt = 0)")
        ax.plot(x, (kp - x) / a_ps, color=C["P"], lw=3.2, label="PA nullcline (dP/dt = 0)")
        ax.plot([0, lim], [0, lim], color=INK2, lw=1.4, ls="--", label="S = P")
        ax.plot(path[:, 1], path[:, 0], color="#555555", lw=1.6, alpha=0.8, label="equilibrium path, age 0 → 55")
        m = sol.t <= age
        if m.sum() > 1:
            ax.plot(sol.y[1][m], sol.y[0][m], color="#14805f", lw=3, label="one patient from birth")
            ax.plot(sol.y[1][m][-1], sol.y[0][m][-1], "o", color="#14805f", ms=6)
        se, pe = eq(age)
        ax.plot(pe, se, "o", ms=15, color=INK, mec="white", mew=1.5, zorder=5, label="stable coexistence point")
        dom = "crossover (S* = P*)" if abs(se - pe) < 0.01 else ("SA dominant" if se > pe else "PA dominant")
        ax.set_title(f"Age {age:g}: {dom}\nS* = {se:.2f}, P* = {pe:.2f}\nK_s = {ks:.2f}, K_p = {kp:.2f}",
                     loc="left", fontsize=17, fontweight="bold", color=INK)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("P (Pseudomonas, relative abundance)", color=INK, fontsize=18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("S (Staphylococcus, relative abundance)", color=INK, fontsize=18)
    axes[-1].legend(frameon=True, facecolor=SURF, edgecolor="#000000", fontsize=14, loc="upper right", labelcolor=INK)
    fig.suptitle(f"Phase portraits with K frozen at each age  (r_s = {r_s:.2f}, r_p = {r_p:.2f} per year; "
                 f"α_sp = {a_sp:.2f}, α_ps = {a_ps:.2f})", x=0.01, ha="left", fontsize=18, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(RESULTS, "poster_option2", "fig9_phase_portraits_by_age.png")
    fig.savefig(out, dpi=300, facecolor=SURF)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
