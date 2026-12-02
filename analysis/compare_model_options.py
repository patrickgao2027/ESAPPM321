"""
Side-by-side comparison of the three candidate poster models:

    1  constant staged      K = median single-species peak (constant), logistic r, one alpha pair
                            (results/age_groups/r_shared/params.csv, group "all" = alphas/alphas_comparison)
    2  linear K, constant   K(age) linear, r refitted, one alpha pair     (results/age_groups/linear_K)
    3  linear K, split      K(age) linear, r refitted, pediatric / adult alpha pairs

Outputs (results/model_options/):
    options_table.csv     one row per option x mode: parameters and R^2 scores
    options_equilibrium.png   S*(age), P*(age) per option vs observed co-infected means by age

Usage (from the CF_Math folder; run age_groups/fit_linear_K_age.py first):
    python analysis/compare_model_options.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "age_groups"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402
from fit_linear_K_age import Kage, equilibrium  # noqa: E402

OUT = os.path.join(RESULTS, "model_options")
C = {"P": "#2a78d6", "S": "#eb6834"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"
BINS = [0, 1, 6, 12, 18, 25, 35, 60]
COLS = ["option", "mode", "K_s", "K_p", "r_s", "r_p", "alpha_sp", "alpha_ps", "n_patients", "n_scored",
        "R2", "R2_S", "R2_P", "R2_vs_eq", "R2_persist", "S*(0.5)", "P*(0.5)", "S*(10)", "P*(10)", "S*(25)",
        "P*(25)", "S*(40)", "P*(40)"]


def main():
    os.makedirs(OUT, exist_ok=True)
    K = Kage()
    c = pd.read_csv(os.path.join(RESULTS, "age_groups", "r_shared", "params.csv"))
    c = c[c.group == "all"]
    lin = pd.read_csv(os.path.join(RESULTS, "age_groups", "linear_K", "params.csv"))
    rows = []
    for r in c.itertuples():
        row = {"option": "1 constant staged", "mode": r.mode, "K_s": f"{r.K_s:.3f}", "K_p": f"{r.K_p:.3f}",
               "r_s": r.r_s, "r_p": r.r_p, "alpha_sp": f"{r.alpha_sp:.3f}", "alpha_ps": f"{r.alpha_ps:.3f}",
               "n_patients": r.n_patients, "n_scored": r.n_scored, "R2": r.R2, "R2_S": r.R2_S, "R2_P": r.R2_P,
               "R2_vs_eq": r.R2_vs_eq, "R2_persist": r.R2_persist}
        for a in (0.5, 10, 25, 40):
            row[f"S*({a:g})"], row[f"P*({a:g})"] = r.S_star, r.P_star
        rows.append(row)
    kstr_s, kstr_p = f"{K.s0:.3f}{K.s1:+.4f}·age", f"{K.p0:.3f}{K.p1:+.4f}·age"
    for mode in ("coinfected", "full"):
        q = lin[lin["mode"] == mode]
        ca = q[q.version == "constant alpha"].iloc[0]
        rows.append({"option": "2 linear K, constant alpha", "mode": mode, "K_s": kstr_s, "K_p": kstr_p,
                     "r_s": ca.r_s, "r_p": ca.r_p, "alpha_sp": f"{ca.alpha_sp:.3f}", "alpha_ps": f"{ca.alpha_ps:.3f}",
                     **{k: ca[k] for k in COLS if k in ca.index and k not in ("mode", "alpha_sp", "alpha_ps", "r_s", "r_p")}})
        ped = q[(q.version == "split alpha") & (q.group == "pediatric")].iloc[0]
        adu = q[(q.version == "split alpha") & (q.group == "adult")].iloc[0]
        com = q[(q.version == "split alpha") & (q.group == "combined")].iloc[0]
        row = {"option": "3 linear K, split alpha", "mode": mode, "K_s": kstr_s, "K_p": kstr_p,
               "r_s": com.r_s, "r_p": com.r_p,
               "alpha_sp": f"ped {ped.alpha_sp:.3f} / adult {adu.alpha_sp:.3f}",
               "alpha_ps": f"ped {ped.alpha_ps:.3f} / adult {adu.alpha_ps:.3f}",
               **{k: com[k] for k in ("n_patients", "n_scored", "R2", "R2_S", "R2_P", "R2_vs_eq", "R2_persist")}}
        for a in (0.5, 10):
            row[f"S*({a:g})"], row[f"P*({a:g})"] = ped[f"S*({a:g})"], ped[f"P*({a:g})"]
        for a in (25, 40):
            row[f"S*({a:g})"], row[f"P*({a:g})"] = adu[f"S*({a:g})"], adu[f"P*({a:g})"]
        rows.append(row)
    tab = pd.DataFrame(rows)[COLS].sort_values(["mode", "option"])
    tab.to_csv(os.path.join(OUT, "options_table.csv"), index=False)
    with pd.option_context("display.width", 260):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- figure: 2 rows (mode) x 3 cols (option) ----
    df = load_data()
    ages = np.linspace(0.05, 55, 400)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), facecolor=SURF, sharey=True, sharex=True)
    for i, mode in enumerate(("coinfected", "full")):
        obs = pd.concat([pd.DataFrame({"age": t, "S": S, "P": P}) for t, S, P in coinfected_trajectories(df, mode, 3)])
        obs["bin"] = pd.cut(obs.age, BINS, right=False)
        g = obs.groupby("bin", observed=True).agg(age=("age", "median"), S=("S", "mean"), P=("P", "mean"),
                                                  n=("S", "size"))
        q = lin[lin["mode"] == mode]
        cr = c[c["mode"] == mode].iloc[0]
        for j in range(3):
            ax = axes[i, j]
            ax.set_facecolor(SURF)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color=GRID, lw=0.8)
            for sp in ("S", "P"):
                ax.scatter(g.age, g[sp], s=np.clip(g.n, 15, 160), color=C[sp], alpha=0.3, edgecolor=C[sp],
                           label=f"observed mean {sp}")
            if j == 0:
                ax.hlines(cr.S_star, 0, 55, color=C["S"], lw=2.4, label="S*")
                ax.hlines(cr.P_star, 0, 55, color=C["P"], lw=2.4, label="P*")
                ax.hlines(cr.K_s, 0, 55, color=C["S"], lw=1, ls="--", alpha=0.5, label="K_s")
                ax.hlines(cr.K_p, 0, 55, color=C["P"], lw=1, ls="--", alpha=0.5, label="K_p")
                title, r2 = "1  Constant staged", cr.R2
            elif j == 1:
                ca = q[q.version == "constant alpha"].iloc[0]
                s, p = equilibrium(ages, ca.alpha_sp, ca.alpha_ps, K)
                ax.plot(ages, s, color=C["S"], lw=2.4, label="S*")
                ax.plot(ages, p, color=C["P"], lw=2.4, label="P*")
                title, r2 = "2  Linear K(age), constant alpha", ca.R2
            else:
                for gname, lo, hi in (("pediatric", 0, 18), ("adult", 18, 55)):
                    rr = q[(q.version == "split alpha") & (q.group == gname)].iloc[0]
                    a = ages[(ages >= lo) & (ages < hi)]
                    s, p = equilibrium(a, rr.alpha_sp, rr.alpha_ps, K)
                    ax.plot(a, np.maximum(s, 0), color=C["S"], lw=2.4, label="S*" if lo == 0 else None)
                    ax.plot(a, np.maximum(p, 0), color=C["P"], lw=2.4, label="P*" if lo == 0 else None)
                ax.axvline(18, color=GRID, lw=1.5)
                title = "3  Linear K(age), split alpha (ped / adult)"
                r2 = q[(q.version == "split alpha") & (q.group == "combined")].iloc[0].R2
            if j > 0:
                ax.plot(ages, K.Ks(ages), color=C["S"], lw=1, ls="--", alpha=0.5, label="K_s(age)")
                ax.plot(ages, K.Kp(ages), color=C["P"], lw=1, ls="--", alpha=0.5, label="K_p(age)")
            ax.set_title(f"{title}\n{mode} trajectories, R² vs mean = {r2:.3f}", loc="left", fontsize=10,
                         fontweight="bold")
            ax.set_ylim(0, 0.85)
            if i == 1:
                ax.set_xlabel("Age (years)", color=INK2)
            if j == 0:
                ax.set_ylabel("Relative abundance", color=INK2)
            if i == 0:
                ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "options_equilibrium.png"), dpi=135, facecolor=SURF)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
