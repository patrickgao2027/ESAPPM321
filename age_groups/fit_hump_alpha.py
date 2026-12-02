"""
PA's effect on SA (alpha_sp) rises through childhood, peaks, then falls in adulthood
(SA regaining competitiveness); SA's effect on PA (alpha_ps) stays constant.
K(age) and r are option 2's (age_groups/fit_linear_K_age.py), unchanged.

    alpha_sp(age) = a + b1 * min(age, T) + b2 * max(age - T, 0)     b1 >= 0, b2 <= 0
    alpha_ps      = c

Parameter vector x = [a, b1, b2, c, T]:
    hump, peak at 19   T fixed at 19 (4 fitted: a, b1, b2, c)
    hump, peak fitted  T fitted in [5, 45] (5 fitted), as a sensitivity check
Compared on the same samples with:
    option 2 (both constant)          = [0.258, 0, 0, 0.368, 19]
    PA effect on SA declines (linear) = from age_groups/one_alpha_varying/params.json

Fit: least squares on the co-infected trajectories ("full" mode), SLSQP, multi-start; the
usual constraints (0 <= alpha <= 20, alpha_sp*alpha_ps < 1, positive coexistence point) are
checked on an age grid 0-55.

Outputs (<RESULTS>/age_groups/hump_alpha/):
    compare.csv, band_pa_share.csv, simulation_crossover_summary.csv, params.json
    alphas_by_age.png, equilibrium_models.png, pa_share_models.png, simulation_timeseries.png

Usage (from the CF_Math folder; averaged table):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_hump_alpha.py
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

OUT = os.path.join(RESULTS, "age_groups", "hump_alpha")
MODE = "full"
COLORS = {"option 2 (both constant)": "#14805f", "PA effect on SA declines (linear)": "#7fb2ea",
          "hump, peak at 19": "#2a78d6", "hump, peak fitted": "#8a5cd1"}


def hump_alphas(x, age):
    """x = [a, b1, b2, c, T]; works for scalar or array age."""
    age = np.asarray(age, float)
    a, b1, b2, c, T = x
    asp = a + b1 * np.minimum(age, T) + b2 * np.maximum(age - T, 0)
    return asp, c + 0 * age


la.alphas = hump_alphas          # every model function in `la` now uses the hump form


def fit(trajs, r, K, x_start, free_peak, n_starts, seed):
    rng = np.random.default_rng(seed)
    T0 = x_start[4]
    to_x = (lambda th: np.asarray(th, float)) if free_peak else (lambda th: np.r_[th, T0])
    cons = [{"type": "ineq", "fun": lambda th: la.cons_values(to_x(th), K)},
            {"type": "ineq", "fun": lambda th: th[1]},        # b1 >= 0  (rises in childhood)
            {"type": "ineq", "fun": lambda th: -th[2]}]       # b2 <= 0  (falls in adulthood)
    bounds = [(0, 20), (0, 1), (-1, 0), (0, 20)] + ([(5, 45)] if free_peak else [])
    th_start = list(x_start) if free_peak else list(x_start[:4])
    starts = [np.array(th_start)]
    while len(starts) < n_starts:
        th = [rng.uniform(0, 0.6), rng.uniform(0, 0.06), -rng.uniform(0, 0.06), rng.uniform(0, 0.8)]
        if free_peak:
            th.append(rng.uniform(10, 30))
        if la.feasible(to_x(th), K):
            starts.append(np.array(th))
    best = None
    for th0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(lambda th: la.loss(to_x(th), r, K, trajs), th0, method="SLSQP", bounds=bounds,
                           constraints=cons, options={"maxiter": 200})
        x = to_x(res.x)
        ok = la.feasible(x, K) and x[1] >= -1e-9 and x[2] <= 1e-9
        key = (not ok, res.fun)
        if best is None or key < best[0]:
            best = (key, x)
    return best[1], not best[0][0]


def binding(x, K, tol=1e-3):
    v = la.cons_values(x, K)
    n = len(la.AGE_GRID)
    names = ["alpha_sp = 0", "alpha_ps = 0", "alpha_sp = 20", "alpha_ps = 20", "alpha_sp*alpha_ps = 1",
             "S* = 0", "P* = 0"]
    hit = [nm for i, nm in enumerate(names) if v[i * n:(i + 1) * n].min() < tol]
    if abs(x[1]) < 1e-6:
        hit.append("rising slope = 0")
    if abs(x[2]) < 1e-6:
        hit.append("falling slope = 0")
    return ", ".join(hit) or "none"


def style(ax):
    ax.set_facecolor(la.SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=la.GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peak", type=float, default=19.0)
    ap.add_argument("--starts", type=int, default=10)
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

    models = {"option 2 (both constant)": (np.array([c["alpha_sp"], 0, 0, c["alpha_ps"], args.peak]), 2, True)}
    ov = os.path.join(RESULTS, "age_groups", "one_alpha_varying", "params.json")
    if os.path.exists(ov):
        xs = json.load(open(ov))
        xd = next(v for k, v in xs.items() if k.startswith("x ="))["PA effect on SA declines"]
        models["PA effect on SA declines (linear)"] = (np.array([xd[0], xd[1], xd[1], xd[2], args.peak]), 3, True)
    x_start = np.array([c["alpha_sp"], 0.0, 0.0, c["alpha_ps"], args.peak])
    x, ok = fit(fit_trajs, r, K, x_start, False, args.starts, args.seed)
    models[f"hump, peak at {args.peak:g}"] = (x, 4, ok)
    print(f"hump, peak {args.peak:g}: a={x[0]:.4f} b1={x[1]:+.5f} b2={x[2]:+.5f} c={x[3]:.4f} feasible={ok} "
          f"({time.time() - t0:.0f}s)")
    xf, okf = fit(fit_trajs, r, K, x, True, args.starts, args.seed)
    models["hump, peak fitted"] = (xf, 5, okf)
    print(f"hump, peak fitted: a={xf[0]:.4f} b1={xf[1]:+.5f} b2={xf[2]:+.5f} c={xf[3]:.4f} T={xf[4]:.2f} "
          f"feasible={okf} ({time.time() - t0:.0f}s)")
    COLORS[f"hump, peak at {args.peak:g}"] = COLORS.get(f"hump, peak at {args.peak:g}", "#2a78d6")

    tr = la.trajectories(df, MODE)
    sets = {"all with PA or SA": df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)],
            "co-infected only": df[(df.state == "both") & (df.S + df.P > 0.02)],
            "single-species only": df[df.state.isin(["PA", "SA"]) & (df.S + df.P > 0.02)]}
    rows, bands, sims, runs_by = [], [], [], {}
    for name, (x, k, ok) in models.items():
        asp = la.alphas(x, np.array([0, x[4], 55]))[0]
        row = {"model": name, "fitted_params": k, "feasible": ok,
               "alpha_sp_age0": float(asp[0]), "alpha_sp_at_peak": float(asp[1]), "peak_age": float(x[4]),
               "alpha_sp_age55": float(asp[2]), "alpha_ps": float(x[3]),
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
        cx, runs = la.simulate_runs(x, r, K)
        runs_by[name] = runs
        early = cx[cx.start_age < 10]
        row["sim_crossover_runs_started_<10"] = (f"{early.crossover_age.median():.2f} "
                                                 f"({int((early.outcome == 'crossed').sum())}/{len(early)} crossed)")
        sims.append(cx.assign(model=name))
        rows.append(row)
        print(f"  scored {name} ({time.time() - t0:.0f}s)")
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(OUT, "compare.csv"), index=False)
    pd.concat(bands).to_csv(os.path.join(OUT, "band_pa_share.csv"), index=False)
    pd.concat(sims).groupby(["model", "start_age"]).agg(
        runs=("outcome", "size"), crossed=("outcome", lambda v: int((v == "crossed").sum())),
        crossover_median=("crossover_age", "median"), crossover_min=("crossover_age", "min"),
        crossover_max=("crossover_age", "max")).to_csv(os.path.join(OUT, "simulation_crossover_summary.csv"))
    write_json(os.path.join(OUT, "params.json"),
               {"form": "alpha_sp = a + b1*min(age,T) + b2*max(age-T,0); alpha_ps = c; x = [a, b1, b2, c, T]",
                "r_s": r[0], "r_p": r[1], "K_linear": j["K_linear"],
                "models": {n: list(map(float, m[0])) for n, m in models.items()}})

    # ---- figures ----
    ages = np.linspace(0.05, 55, 500)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), facecolor=la.SURF, sharey=True)
    for ax, (lab, i) in zip(axes, (("α_sp(age): effect of PA on SA", 0), ("α_ps: effect of SA on PA", 1))):
        style(ax)
        for name, (x, _k, _ok) in models.items():
            ax.plot(ages, la.alphas(x, ages)[i], color=COLORS[name], lw=2.2, label=name)
        ax.axvline(args.peak, color=la.GRID, lw=1.5, ls=":")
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
    names = list(models)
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
    fig.savefig(os.path.join(OUT, "equilibrium_models.png"), dpi=140, facecolor=la.SURF)
    plt.close(fig)

    d = sets["all with PA or SA"].copy()
    d["D"] = d.P / (d.S + d.P)
    fine = [0, 1, 6, 10, 14, 18, 22, 26, 30, 60]
    d["band"] = pd.cut(d.age_years, fine, right=False)
    bm = d.groupby("band", observed=True).agg(age=("age_years", "median"), D=("D", "mean"), n=("D", "size"))
    fig, ax = plt.subplots(figsize=(9.5, 5.2), facecolor=la.SURF)
    style(ax)
    ax.scatter(bm.age, bm.D, s=np.clip(bm.n / 2, 20, 200), marker="s", color=la.INK, zorder=5,
               label="observed mean PA share (age bands 0-1, 1-6, 6-10, 10-14, 14-18, 18-22, 22-26, 26-30, 30+)")
    for name, (x, _k, _ok) in models.items():
        s, p = la.equilibrium(x, K, ages)
        ax.plot(ages, p / np.clip(s + p, 1e-9, None), color=COLORS[name], lw=2.2, label=name)
    ax.axhline(0.5, color=la.INK2, lw=0.8)
    ax.set_xlabel("Age (years)", color=la.INK2)
    ax.set_ylabel("PA share  P / (S + P)", color=la.INK2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, 55)
    ax.set_title("Predicted PA share vs age", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pa_share_models.png"), dpi=150, facecolor=la.SURF)
    plt.close(fig)

    hname = f"hump, peak at {args.peak:g}"
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), facecolor=la.SURF, sharey=True)
    for ax, a0 in zip(axes, (0.1, 5, 15, 25)):
        style(ax)
        for st, t, y in runs_by[hname]:
            if st == a0:
                ax.plot(t, y[0], color=la.C["S"], lw=0.7, alpha=0.25)
                ax.plot(t, y[1], color=la.C["P"], lw=0.7, alpha=0.25)
        aa = np.linspace(a0, la.END_AGE, 300)
        s, p = la.equilibrium(models[hname][0], K, aa)
        ax.plot(aa, s, color=la.C["S"], lw=2.6, ls="--")
        ax.plot(aa, p, color=la.C["P"], lw=2.6, ls="--")
        ax.set_xlim(a0, la.END_AGE)
        ax.set_ylim(0, 1)
        ax.set_title(f"Start at age {a0:g}", loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("Age (years)", color=la.INK2)
    axes[0].set_ylabel("Relative abundance", color=la.INK2)
    fig.suptitle(f"{hname}: simulated runs (thin) and equilibrium (dashed)", x=0.01, ha="left", fontsize=9,
                 color=la.INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "simulation_timeseries.png"), dpi=130, facecolor=la.SURF)
    plt.close(fig)

    show = ["model", "fitted_params", "alpha_sp_age0", "alpha_sp_at_peak", "peak_age", "alpha_sp_age55", "alpha_ps",
            "constraints_at_limit", "equilibrium_crossover", "sim_crossover_runs_started_<10", "R2_vs_mean", "AIC",
            "BA [all with PA or SA]", "kappa [all with PA or SA]", "kappa [co-infected only]", "band_gap_PA_share"]
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 60):
        print(comp[show].T.to_string())
        print(pd.concat(bands).pivot(index="model", columns="band", values="D_model").round(3).to_string())
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
