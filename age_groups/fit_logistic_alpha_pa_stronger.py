"""
Logistic alpha_sp(age) where PA ends up the stronger competitor; SA's competitive effect stays constant.

    alpha_sp(age) = a0 + (a1 - a0) / (1 + exp(-k (age - m)))     PA's effect on SA: grows through
                                                                 childhood, levels out in adulthood
    alpha_ps      constant                                      SA's effect on PA

Imposed (from biology, not from the fit):
    a0 <= alpha_ps              PA is no stronger than SA in childhood
    a1  = ratio * alpha_ps      in adulthood PA is `ratio` times as strong as SA, ratio = 1.25, 1.5, 2, 3
Fitted: a0, k, m, alpha_ps (bounds 0 <= alpha <= 20, 0.05 <= k <= 5 per year, 0 <= m <= 40).
K(age) linear and r fixed, as in option 2 (age_groups/linear_K/params.json). Same co-infected
trajectories as option 2 (full mode, 798 scored samples), least squares, SLSQP from several starts.

Two versions for each ratio:
    coexistence   plus the usual constraints at every age in the data (checked every 0.25 y):
                  alpha_sp*alpha_ps < 1, alpha_sp < K_s/K_p, alpha_ps < K_p/K_s
    bounds only   nothing else (PA may exclude SA at older ages)

Scores as in age_groups/fit_logistic_alpha.py: fit error, equilibrium crossover, simulated patient from
birth (S0 = 0.05, P0 = 0.01 at 0.1 y), balanced accuracy (equilibrium prediction, 1,635 samples), mean PA
share by age band.

Outputs (<RESULTS>/age_groups/logistic_alpha_pa_stronger/): fits.csv, band_pa_share.csv, pa_stronger.png

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_logistic_alpha_pa_stronger.py
"""

import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("model", "age_groups"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import fit_linear_K_age as flk  # noqa: E402
import fit_logistic_alpha as fl  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "age_groups", "logistic_alpha_pa_stronger")
EPS = 1e-6
AGES = np.arange(0, 55.01, 0.05)
RATIOS = (1.25, 1.5, 2.0, 3.0)
BOUNDS = [(0, 20), (0.05, 5), (0, 40), (0, 20)]          # a0, k, m, alpha_ps
STARTS = [(0.0, 1.0, 10, 0.2), (0.1, 1.0, 15, 0.25), (0.0, 0.5, 5, 0.15), (0.05, 2.0, 18, 0.3),
          (0.0, 1.0, 25, 0.1), (0.15, 0.3, 12, 0.3)]
C = {"S": "#eb6834", "P": "#2a78d6"}
RATIO_COLORS = {1.25: "#7fb3e8", 1.5: "#4a8fd9", 2.0: "#1f62b0", 3.0: "#0d3a73"}


def full(z, ratio):
    a0, k, m, aps = z
    return np.array([a0, ratio * aps, k, m, aps])


def fit(ratio, variant, r, K, trajs, lo, hi):
    grid = np.arange(lo, hi + 1e-9, 0.25)
    kr = K.Ks(grid) / K.Kp(grid)
    cons = [{"type": "ineq", "fun": lambda z: np.array([z[3] - z[0]])}]          # a0 <= alpha_ps
    if variant == "coexistence":
        def coex(z):
            x = full(z, ratio)
            asp = fl.a_sp(x, grid)
            return np.concatenate([(1 - EPS) - asp * x[4], (1 - EPS) * kr - asp, (1 - EPS) / kr - x[4]])
        cons.append({"type": "ineq", "fun": coex})
    best = None
    for z0 in STARTS:
        z0 = np.array(z0, float)
        z0[0] = min(z0[0], z0[3])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(lambda z: fl.loss(full(z, ratio), r, K, trajs), z0, method="SLSQP", bounds=BOUNDS,
                           constraints=cons, options={"maxiter": 300})
        ok = all(np.all(c["fun"](res.x) >= -1e-7) for c in cons)
        print(f"  ratio {ratio} {variant:12s} start {np.round(z0, 2)} -> {np.round(res.x, 4)}  SSE {res.fun:.3f}"
              f"{'' if ok else '  infeasible'}", flush=True)
        if ok and (best is None or res.fun < best.fun):
            best = res
    return full(best.x, ratio), float(best.fun)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    K = flk.Kage()
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    r = (j["r_s"], j["r_p"])
    ca = j["alphas"]["constant_all_full"]
    trajs = coinfected_trajectories(df, "full", 3)
    lo, hi = min(t.min() for t, _S, _P in trajs), max(t.max() for t, _S, _P in trajs)
    print(f"r = {r}; {len(trajs)} trajectories, ages {lo:.2f}-{hi:.2f}", flush=True)

    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)].copy()
    obs, ages_d = (d.P > d.S).astype(int).to_numpy(), d.age_years.to_numpy()
    d["band"] = pd.cut(d.age_years, fl.BANDS, right=False, labels=fl.BAND_LABELS)
    d["D"] = d.P / (d.S + d.P)

    models = {("option 2 (constant alpha)", None, "-"):
              np.array([ca["alpha_sp"], ca["alpha_sp"], 1.0, 0.0, ca["alpha_ps"]])}
    for variant in ("coexistence", "bounds only"):
        for ratio in RATIOS:
            x, _sse = fit(ratio, variant, r, K, trajs, lo, hi)
            models[(f"PA {ratio:g}x stronger as adult ({variant})", ratio, variant)] = x

    rows, bands, curves = [], [], {}
    for (name, ratio, variant), x in models.items():
        _s, _p, domd, _ = fl.eq_pred(fl.a_sp(x, ages_d), x[4], K, ages_d)
        s, p, _dom, reg = fl.eq_pred(fl.a_sp(x, AGES), x[4], K, AGES)
        cross = AGES[1:][np.diff(np.sign(p - s)) > 0]
        tb, yb = fl.from_birth(x, r, K)
        up = np.where(np.diff(np.sign(yb[1] - yb[0])) > 0)[0]
        exc = AGES[reg == "PA excludes SA"]
        aspA = fl.a_sp(x, AGES)
        pa_stronger = AGES[aspA > x[4]]
        rows.append({"model": name, "constraints": variant, "adult ratio": ratio,
                     "alpha_sp child (a0)": x[0], "alpha_sp adult (a1)": x[1],
                     "midpoint m (y)": x[3] if ratio else np.nan, "steepness k (1/y)": x[2] if ratio else np.nan,
                     "alpha_sp at 1 / 10 / 18 / 30 y": " / ".join(f"{v:.3f}" for v in fl.a_sp(x, [1, 10, 18, 30])),
                     "alpha_ps": x[4], "PA stronger from age": float(pa_stronger.min()) if len(pa_stronger) else np.nan,
                     "SSE": fl.loss(x, r, K, trajs),
                     "equilibrium crossover": float(cross[0]) if len(cross) else np.nan,
                     "patient from birth crosses at": float(tb[up[-1] + 1]) if len(up) else np.nan,
                     "PA excludes SA from age": float(exc.min()) if len(exc) else np.nan,
                     "BA equilibrium": fl.bal_acc(obs, domd)})
        d["Dm"] = _p / np.maximum(_s + _p, 1e-12)
        b = d.groupby("band", observed=True).agg(n=("D", "size"), D_obs=("D", "mean"), D_model=("Dm", "mean"))
        b.insert(0, "model", name)
        bands.append(b.reset_index())
        curves[(name, ratio, variant)] = (x, s, p, tb, yb)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "fits.csv"), index=False)
    bt = pd.concat(bands)
    bt.to_csv(os.path.join(OUT, "band_pa_share.csv"), index=False)
    with pd.option_context("display.width", 300, "display.max_colwidth", 50):
        print(tab.drop(columns="model").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(bt.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # figure: one row per constraint version; alpha curves, equilibria, patient from birth
    obs_b = d.groupby("band", observed=True).agg(age=("age_years", "mean"), S=("S", "mean"), P=("P", "mean"))
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), facecolor="white", sharex=True)
    for row, variant in zip(axes, ("coexistence", "bounds only")):
        sel = [(k, v) for k, v in curves.items() if k[2] in (variant, "-")]
        for (name, ratio, _v), (x, s, p, tb, yb) in sel:
            col, ls = (RATIO_COLORS[ratio], "-") if ratio else ("#888888", ":")
            lab = f"{ratio:g}x" if ratio else "poster (constant)"
            row[0].plot(AGES, fl.a_sp(x, AGES), color=col, ls=ls, lw=2.2, label=f"α_sp, {lab}")
            row[0].axhline(x[4], color=col, ls="--", lw=1)
            row[1].plot(AGES, s, color=col, ls=ls, lw=2)
            row[1].plot(AGES, p, color=col, ls=ls, lw=2, alpha=0.6)
            row[2].plot(tb, yb[0], color=col, ls=ls, lw=2, label=lab)
            row[2].plot(tb, yb[1], color=col, ls=ls, lw=2, alpha=0.6)
        row[0].plot([], [], color="#444", ls="--", lw=1, label="α_ps (constant), same colour")
        for ax in row[1:]:
            ax.scatter(obs_b.age, obs_b.S, color=C["S"], s=45, zorder=5, label="observed mean S")
            ax.scatter(obs_b.age, obs_b.P, color=C["P"], s=45, zorder=5, label="observed mean P")
            ax.set_ylim(0, 0.85)
        row[0].set_title(f"{variant}: α_sp(age) (PA on SA) vs α_ps (SA on PA)", loc="left", fontweight="bold",
                         fontsize=10)
        row[1].set_title("Equilibrium S* (falling) and P* (rising)", loc="left", fontweight="bold", fontsize=10)
        row[2].set_title("Patient from birth: S (falling) and P (rising)", loc="left", fontweight="bold", fontsize=10)
        row[0].legend(fontsize=7.5, frameon=False)
        row[2].legend(fontsize=7.5, frameon=False, loc="upper center", ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("Age (years)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pa_stronger.png"), dpi=150, facecolor="white")
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
