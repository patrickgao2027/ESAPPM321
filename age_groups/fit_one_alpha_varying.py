"""
One competition coefficient changes linearly with age, the other stays constant.
K(age) and r are option 2's (age_groups/fit_linear_K_age.py), unchanged.

Notation (as everywhere in this project):
    alpha_sp = effect of PA on SA   (in dS/dt: S + alpha_sp * P)
    alpha_ps = effect of SA on PA   (in dP/dt: P + alpha_ps * S)

Four variants, 3 fitted parameters each (slope sign constrained):
    PA effect on SA grows      alpha_sp = a + b*age, b >= 0;  alpha_ps = c
    PA effect on SA declines   alpha_sp = a + b*age, b <= 0;  alpha_ps = c
    SA effect on PA grows      alpha_sp = a;  alpha_ps = c + d*age, d >= 0
    SA effect on PA declines   alpha_sp = a;  alpha_ps = c + d*age, d <= 0

Fitted on the co-infected trajectories ("full" mode: every sample from the first co-infection on),
with the same constraints checked on an age grid 0-55 (see fit_linear_K_linear_alpha.py).
Compared with option 2 (both constant) and option 2b (both linear), on the same samples.

Outputs (<RESULTS>/age_groups/one_alpha_varying/):
    compare.csv, band_pa_share.csv, simulation_crossover_summary.csv, params.json
    alphas_by_age.png, equilibrium_variants.png, pa_share_variants.png

Usage (from the CF_Math folder; averaged table):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_one_alpha_varying.py
"""

import argparse
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("model", "age_groups", "analysis"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import fit_linear_K_linear_alpha as la  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data, write_json  # noqa: E402
from fit_linear_K_age import Kage  # noqa: E402

OUT = os.path.join(RESULTS, "age_groups", "one_alpha_varying")
MODE = "full"
# name: (index of the slope in the 4-vector [a, b, c, d], sign of the slope)
VARIANTS = {
    "PA effect on SA grows": (1, +1),
    "PA effect on SA declines": (1, -1),
    "SA effect on PA grows": (3, +1),
    "SA effect on PA declines": (3, -1),
}
COLORS = {"option 2 (both constant)": "#14805f", "PA effect on SA grows": "#2a78d6",
          "PA effect on SA declines": "#7fb2ea", "SA effect on PA grows": "#eb6834",
          "SA effect on PA declines": "#f2a37f", "option 2b (both linear)": "#8a5cd1"}


def to_x(theta, slope_idx):
    """theta = [a, c, slope] -> 4-vector [a, b, c, d] with the other slope fixed at 0."""
    x = np.array([theta[0], 0.0, theta[1], 0.0])
    x[slope_idx] = theta[2]
    return x


def fit_variant(trajs, r, K, slope_idx, sign, x_const, n_starts, seed):
    rng = np.random.default_rng(seed)
    cons = [{"type": "ineq", "fun": lambda th: la.cons_values(to_x(th, slope_idx), K)},
            {"type": "ineq", "fun": lambda th: sign * th[2]}]
    starts = [np.array([x_const[0], x_const[1], 0.0])]
    while len(starts) < n_starts:
        th = np.array([rng.uniform(0, 1.2), rng.uniform(0, 1.2), sign * rng.uniform(0, 0.03)])
        if la.feasible(to_x(th, slope_idx), K):
            starts.append(th)
    best = None
    for th0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(lambda th: la.loss(to_x(th, slope_idx), r, K, trajs), th0, method="SLSQP",
                           constraints=cons, options={"maxiter": 200})
        ok = la.feasible(to_x(res.x, slope_idx), K) and sign * res.x[2] >= -1e-9
        key = (not ok, res.fun)
        if best is None or key < best[0]:
            best = (key, res)
    return to_x(best[1].x, slope_idx), not best[0][0]


def binding(x, K, tol=1e-3):
    """Which constraints sit on their limit somewhere on the age grid."""
    v = la.cons_values(x, K)
    n = len(la.AGE_GRID)
    names = ["alpha_sp = 0", "alpha_ps = 0", "alpha_sp = 20", "alpha_ps = 20", "alpha_sp*alpha_ps = 1",
             "S* = 0", "P* = 0"]
    hit = [nm for i, nm in enumerate(names) if v[i * n:(i + 1) * n].min() < tol]
    return ", ".join(hit) or "none"


def style(ax):
    ax.set_facecolor(la.SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=la.GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    df["pid"] = df.dataset + "|" + df.subject.astype(str)
    K = Kage()
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    r = (j["r_s"], j["r_p"])
    c = j["alphas"][f"constant_all_{MODE}"]
    fit_trajs = coinfected_trajectories(df, MODE, 3)

    models = {"option 2 (both constant)": (np.array([c["alpha_sp"], 0, c["alpha_ps"], 0]), 2, True)}
    for name, (idx, sign) in VARIANTS.items():
        x, ok = fit_variant(fit_trajs, r, K, idx, sign, (c["alpha_sp"], c["alpha_ps"]), args.starts, args.seed)
        models[name] = (x, 3, ok)
        print(f"{name}: a={x[0]:.4f} b={x[1]:+.5f} c={x[2]:.4f} d={x[3]:+.5f} feasible={ok} ({time.time() - t0:.0f}s)")
    lj = os.path.join(RESULTS, "age_groups", "linear_K_linear_alpha", "params.json")
    if os.path.exists(lj):
        models["option 2b (both linear)"] = (np.array(json.load(open(lj))["linear_alpha"][MODE]), 4, True)

    tr = la.trajectories(df, MODE)
    sets = {"all with PA or SA": df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)],
            "co-infected only": df[(df.state == "both") & (df.S + df.P > 0.02)],
            "single-species only": df[df.state.isin(["PA", "SA"]) & (df.S + df.P > 0.02)]}
    rows, bands, sims = [], [], []
    for name, (x, k, ok) in models.items():
        asp0, aps0 = la.alphas(x, 0)
        asp55, aps55 = la.alphas(x, 55)
        row = {"model": name, "fitted_params": k, "feasible": ok,
               "alpha_sp_age0": float(asp0), "alpha_sp_age55": float(asp55),
               "alpha_ps_age0": float(aps0), "alpha_ps_age55": float(aps55),
               "constraints_at_limit": binding(x, K),
               "equilibrium_crossover": ", ".join(f"{v:.1f}" for v in la.crossovers(x, K)) or "none",
               **la.r2_aic(x, r, K, tr, k)}
        for sname, d in sets.items():
            s, p = la.equilibrium(x, K, d.age_years.to_numpy())
            dm = la.dominance((d.P > d.S).astype(int).to_numpy(), (p > s).astype(int))
            row[f"BA [{sname}]"], row[f"kappa [{sname}]"] = dm["balanced_accuracy"], dm["cohen_kappa"]
        d = sets["all with PA or SA"].copy()
        s, p = la.equilibrium(x, K, d.age_years.to_numpy())
        d["D"], d["Dm"] = d.P / (d.S + d.P), p / np.clip(s + p, 1e-9, None)
        d["band"] = pd.cut(d.age_years, la.BANDS, right=False, labels=la.BAND_LABELS)
        b = d.groupby("band", observed=True).agg(n=("D", "size"), D_obs=("D", "mean"), D_model=("Dm", "mean"))
        row["band_gap_PA_share"] = float(np.average((b.D_model - b.D_obs).abs(), weights=b.n))
        b.insert(0, "model", name)
        bands.append(b.reset_index())
        cx, _runs = la.simulate_runs(x, r, K)
        early = cx[cx.start_age < 15]
        row["sim_crossover_runs_started_<15"] = (f"{early.crossover_age.median():.2f} "
                                                 f"({int((early.outcome == 'crossed').sum())}/{len(early)} crossed)")
        sims.append(cx.assign(model=name))
        rows.append(row)
        print(f"  scored {name} ({time.time() - t0:.0f}s)")
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT, "compare.csv"), index=False)
    pd.concat(bands).to_csv(os.path.join(OUT, "band_pa_share.csv"), index=False)
    sm = pd.concat(sims).groupby(["model", "start_age"]).agg(
        runs=("outcome", "size"), crossed=("outcome", lambda v: int((v == "crossed").sum())),
        crossover_median=("crossover_age", "median"), crossover_min=("crossover_age", "min"),
        crossover_max=("crossover_age", "max"))
    sm.to_csv(os.path.join(OUT, "simulation_crossover_summary.csv"))
    write_json(os.path.join(OUT, "params.json"),
               {"r_s": r[0], "r_p": r[1], "K_linear": j["K_linear"],
                "x = [a, b, c, d]; alpha_sp = a + b*age, alpha_ps = c + d*age":
                    {n: list(map(float, m[0])) for n, m in models.items()}})

    # ---- figures ----
    ages = np.linspace(0.05, 55, 500)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), facecolor=la.SURF, sharey=True)
    for ax, (lab, i) in zip(axes, (("α_sp(age): effect of PA on SA", 0), ("α_ps(age): effect of SA on PA", 1))):
        style(ax)
        for name, (x, _k, _ok) in models.items():
            ax.plot(ages, la.alphas(x, ages)[i], color=COLORS[name], lw=2.2,
                    ls=":" if name.startswith("option 2b") else "-", label=name)
        ax.set_title(lab, loc="left", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Age (years)", color=la.INK2)
    axes[0].set_ylabel("Competition coefficient", color=la.INK2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "alphas_by_age.png"), dpi=150, facecolor=la.SURF)
    plt.close(fig)

    obs = pd.concat([pd.DataFrame({"age": t, "S": S, "P": P}) for t, S, P in fit_trajs])
    obs["bin"] = pd.cut(obs.age, [0, 1, 6, 12, 18, 25, 35, 60], right=False)
    g = obs.groupby("bin", observed=True).agg(age=("age", "median"), S=("S", "mean"), P=("P", "mean"), n=("S", "size"))
    names = [n for n in models if not n.startswith("option 2b")]
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 4.4), facecolor=la.SURF, sharey=True)
    for ax, name in zip(axes, names):
        style(ax)
        s, p = la.equilibrium(models[name][0], K, ages)
        ax.plot(ages, s, color=la.C["S"], lw=2.4, label="S*")
        ax.plot(ages, p, color=la.C["P"], lw=2.4, label="P*")
        for sp in ("S", "P"):
            ax.scatter(g.age, g[sp], s=np.clip(g.n, 15, 160), color=la.C[sp], alpha=0.3, edgecolor=la.C[sp])
        xs = la.crossovers(models[name][0], K)
        ax.set_title(f"{name}\ncrossover: {', '.join(f'{v:.1f}' for v in xs) or 'none'}", loc="left",
                     fontweight="bold", fontsize=9.5)
        ax.set_ylim(0, 0.85)
        ax.set_xlim(0, 55)
        ax.set_xlabel("Age (years)", color=la.INK2)
    axes[0].set_ylabel("Relative abundance", color=la.INK2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equilibrium_variants.png"), dpi=140, facecolor=la.SURF)
    plt.close(fig)

    d = sets["all with PA or SA"].copy()
    d["D"] = d.P / (d.S + d.P)
    d["band"] = pd.cut(d.age_years, la.BANDS, right=False, labels=la.BAND_LABELS)
    bm = d.groupby("band", observed=True).agg(age=("age_years", "median"), D=("D", "mean"))
    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor=la.SURF)
    style(ax)
    ax.plot(bm.age, bm.D, "s", color=la.INK, ms=9, label="observed band mean", zorder=5)
    for name, (x, _k, _ok) in models.items():
        s, p = la.equilibrium(x, K, ages)
        ax.plot(ages, p / np.clip(s + p, 1e-9, None), color=COLORS[name], lw=2.2,
                ls=":" if name.startswith("option 2b") else "-", label=name)
    ax.axhline(0.5, color=la.INK2, lw=0.8)
    ax.set_xlabel("Age (years)", color=la.INK2)
    ax.set_ylabel("PA share  P / (S + P)", color=la.INK2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, 55)
    ax.set_title("Predicted PA share vs age for each alpha variant", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pa_share_variants.png"), dpi=150, facecolor=la.SURF)
    plt.close(fig)

    show = ["model", "fitted_params", "alpha_sp_age0", "alpha_sp_age55", "alpha_ps_age0", "alpha_ps_age55",
            "constraints_at_limit", "equilibrium_crossover", "sim_crossover_runs_started_<15", "R2_vs_mean", "AIC",
            "BA [all with PA or SA]", "kappa [all with PA or SA]", "kappa [co-infected only]", "band_gap_PA_share"]
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 60):
        print(comp[show].T.to_string())
        print(pd.concat(bands).pivot(index="model", columns="band", values="D_model").round(3).to_string())
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
