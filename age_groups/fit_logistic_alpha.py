"""
Option 2 with a logistic alpha_sp(age): PA's competitive effect on SA grows through childhood and
levels out in adulthood. K(age) linear and r fixed, as in option 2 (age_groups/linear_K/params.json).

    alpha_sp(age) = a0 + (a1 - a0) / (1 + exp(-k (age - m)))     a0 = childhood level, a1 = adult level,
                                                                 m = age of the midpoint, k = steepness
    alpha_ps      constant

    dS/dt = r_s S (1 - (S + alpha_sp(t) P) / K_s(t))
    dP/dt = r_p P (1 - (P + alpha_ps S) / K_p(t))      t = age in years

Fitted on the co-infected trajectories (full mode, the same 798 scored samples as option 2) by least
squares, SLSQP from several starts. Always: a1 >= a0 (grows with age), 0 <= alpha <= 20, 0.05 <= k <= 5,
0 <= m <= 40. Two versions:
    coexistence   plus the usual constraints at every age in the data (checked every 0.25 y):
                  alpha_sp*alpha_ps < 1, alpha_sp < K_s/K_p, alpha_ps < K_p/K_s
    bounds only   nothing else (lets PA exclude SA at older ages)

Compared with option 2 (constant alphas): fit error, equilibrium crossover, a simulated patient from
birth (S0 = 0.05, P0 = 0.01 at 0.1 y), balanced accuracy of "PA dominant" on the 1,635 samples with PA
or SA (equilibrium prediction), and mean PA share D = P/(S+P) by age band.

Outputs (<RESULTS>/age_groups/logistic_alpha/): fits.csv, band_pa_share.csv, logistic_alpha.png

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_logistic_alpha.py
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
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import fit_linear_K_age as flk  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "age_groups", "logistic_alpha")
EPS = 1e-6
AGES = np.arange(0, 55.01, 0.05)
BANDS, BAND_LABELS = [0, 1, 18, 30, np.inf], ["<1", "1-18", "18-30", "30+"]
BOUNDS = [(0, 20), (0, 20), (0.05, 5), (0, 40), (0, 20)]          # a0, a1, k, m, alpha_ps
C = {"S": "#eb6834", "P": "#2a78d6"}


def a_sp(x, age):
    a0, a1, k, m = x[:4]
    return a0 + (a1 - a0) / (1 + np.exp(-k * (np.asarray(age, float) - m)))


def simulate(x, r, K, t, y0):
    t_u, inv = np.unique(t, return_inverse=True)
    if len(t_u) == 1:
        return np.tile(np.array(y0, float)[:, None], len(t))

    def rhs(tt, y):
        S, P = max(y[0], 0), max(y[1], 0)
        return [r[0] * S * (1 - (S + a_sp(x, tt) * P) / K.Ks(tt)), r[1] * P * (1 - (P + x[4] * S) / K.Kp(tt))]

    sol = solve_ivp(rhs, (t_u[0], t_u[-1]), y0, t_eval=t_u, method="LSODA")
    if not sol.success or sol.y.shape[1] != len(t_u) or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y[:, inv]


def loss(x, r, K, trajs):
    tot = 0.0
    for t, S, P in trajs:
        y = simulate(x, r, K, t, [S[0], P[0]])
        if y is None:
            return 1e10
        tot += np.sum((S - y[0]) ** 2) + np.sum((P - y[1]) ** 2)
    return tot


def constraints(variant, K, lo, hi):
    grid = np.arange(lo, hi + 1e-9, 0.25)
    ratio = K.Ks(grid) / K.Kp(grid)
    cons = [{"type": "ineq", "fun": lambda x: np.array([x[1] - x[0]])}]
    if variant == "coexistence":
        cons.append({"type": "ineq", "fun": lambda x: np.concatenate([
            (1 - EPS) - a_sp(x, grid) * x[4],
            (1 - EPS) * ratio - a_sp(x, grid),
            (1 - EPS) / ratio - x[4]])})
    return cons


def feasible(x, cons):
    return all(np.all(c["fun"](x) >= -1e-7) for c in cons)


def regime(asp, aps, K, ages):
    ratio = K.Ks(ages) / K.Kp(ages)
    pa, sa = asp > ratio, aps > 1 / ratio
    return np.select([~pa & ~sa, pa & ~sa, ~pa & sa], ["coexistence", "PA excludes SA", "SA excludes PA"],
                     "bistable")


def eq_pred(asp, aps, K, ages):
    """Stable equilibrium (S, P) and predicted dominance (1 PA, 0 SA, -1 bistable)."""
    reg = regime(asp, aps, K, ages)
    s, p = flk.equilibrium(ages, asp, aps, K)
    s = np.where(reg == "PA excludes SA", 0, np.where(reg == "SA excludes PA", K.Ks(ages), s))
    p = np.where(reg == "PA excludes SA", K.Kp(ages), np.where(reg == "SA excludes PA", 0, p))
    dom = np.where(reg == "bistable", -1, (p > s).astype(int))
    return s, p, dom, reg


def bal_acc(obs, pred):
    m = pred >= 0
    obs, pred = obs[m], pred[m]
    return ((pred[obs == 1] == 1).mean() + (pred[obs == 0] == 0).mean()) / 2


def fit(variant, r, K, trajs, lo, hi, x_const):
    cons = constraints(variant, K, lo, hi)
    rng = np.random.default_rng(0)
    starts = [np.array([x_const[0], x_const[0], 0.5, 15, x_const[1]])]
    for a0, a1, m in ((0.0, 0.25, 10), (0.05, 0.25, 18), (0.0, 0.5, 12), (0.1, 1.0, 18), (0.0, 1.0, 25),
                      (0.0, 2.0, 15)):
        starts.append(np.array([a0, a1, 1.0, m, 0.3]))
    while len(starts) < 14:
        a0 = rng.uniform(0, 0.3)
        starts.append(np.array([a0, a0 + rng.uniform(0, 1.5), rng.uniform(0.1, 3), rng.uniform(2, 30),
                                rng.uniform(0, 0.5)]))
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(loss, x0, args=(r, K, trajs), method="SLSQP", bounds=BOUNDS, constraints=cons,
                           options={"maxiter": 300})
        ok = feasible(res.x, cons)
        print(f"  {variant:12s} start {np.round(x0, 2)} -> {np.round(res.x, 4)}  SSE {res.fun:.3f}"
              f"{'' if ok else '  infeasible'}", flush=True)
        if ok and (best is None or res.fun < best.fun):
            best = res
    return best


def from_birth(x, r, K, S0=0.05, P0=0.01):
    t = np.linspace(0.1, 55, 5000)
    y = simulate(x, r, K, t, [S0, P0])
    return t, y


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    K = flk.Kage()
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    r = (j["r_s"], j["r_p"])
    ca = j["alphas"]["constant_all_full"]
    x_const = (ca["alpha_sp"], ca["alpha_ps"])
    trajs = coinfected_trajectories(df, "full", 3)
    lo, hi = min(t.min() for t, _S, _P in trajs), max(t.max() for t, _S, _P in trajs)
    print(f"r = {r}; constant alphas {x_const}; {len(trajs)} trajectories, ages {lo:.2f}-{hi:.2f}", flush=True)

    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)].copy()
    obs, ages_d = (d.P > d.S).astype(int).to_numpy(), d.age_years.to_numpy()
    d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
    d["D"] = d.P / (d.S + d.P)

    models = {"option 2 (constant alpha)": np.array([x_const[0], x_const[0], 1.0, 0.0, x_const[1]])}
    for variant in ("coexistence", "bounds only"):
        models[f"logistic alpha_sp ({variant})"] = fit(variant, r, K, trajs, lo, hi, x_const).x

    rows, bands, curves = [], [], {}
    for name, x in models.items():
        asp_d = a_sp(x, ages_d)
        _s, _p, dom, _reg = eq_pred(asp_d, x[4], K, ages_d)
        s, p, _dom, reg = eq_pred(a_sp(x, AGES), x[4], K, AGES)
        coex = reg == "coexistence"
        cross = AGES[1:][(np.diff(np.sign(p - s)) > 0)]
        tb, yb = from_birth(x, r, K)
        up = np.where(np.diff(np.sign(yb[1] - yb[0])) > 0)[0]
        exc = AGES[reg == "PA excludes SA"]
        k_params = 2 if name.startswith("option 2") else 5
        sse = loss(x, r, K, trajs)
        rows.append({"model": name, "alpha_sp child (a0)": x[0], "alpha_sp adult (a1)": x[1],
                     "steepness k (1/y)": x[2] if k_params == 5 else np.nan,
                     "midpoint m (y)": x[3] if k_params == 5 else np.nan,
                     "alpha_sp at 1 / 10 / 18 / 30 y": " / ".join(f"{v:.3f}" for v in a_sp(x, [1, 10, 18, 30])),
                     "alpha_ps": x[4], "fitted params": k_params, "SSE": sse,
                     "equilibrium crossover": float(cross[0]) if len(cross) else np.nan,
                     "patient from birth crosses at": float(tb[up[-1] + 1]) if len(up) else np.nan,
                     "PA excludes SA from age": float(exc.min()) if len(exc) else np.nan,
                     "coexistence at all ages 0-55": bool(coex.all()),
                     "BA equilibrium": bal_acc(obs, dom)})
        d["Dm"] = _p / np.maximum(_s + _p, 1e-12)
        b = d.groupby("band", observed=True).agg(n=("D", "size"), D_obs=("D", "mean"), D_model=("Dm", "mean"))
        b.insert(0, "model", name)
        bands.append(b.reset_index())
        curves[name] = (x, s, p, tb, yb)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "fits.csv"), index=False)
    bt = pd.concat(bands)
    bt.to_csv(os.path.join(OUT, "band_pa_share.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(tab.T.to_string())
        print(bt.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # figure: alpha_sp(age) for each model, then equilibrium + patient from birth per model
    obs_b = d.groupby("band", observed=True).agg(age=("age_years", "mean"), S=("S", "mean"), P=("P", "mean"))
    fig, axes = plt.subplots(1, 1 + len(curves), figsize=(5.2 * (1 + len(curves)), 4.6), facecolor="white")
    ax = axes[0]
    for (name, (x, *_rest)), ls in zip(curves.items(), (":", "-", "--")):
        ax.plot(AGES, a_sp(x, AGES), color=C["P"], ls=ls, lw=2.2, label=f"α_sp, {name}")
        ax.axhline(x[4], color=C["S"], ls=ls, lw=1.2, alpha=0.8)
    ax.plot([], [], color=C["S"], lw=1.2, label="α_ps (constant), same line style")
    ax.set_title("Competition coefficients vs age", loc="left", fontweight="bold", fontsize=11)
    ax.set_xlabel("Age (years)")
    ax.legend(fontsize=7.5, frameon=False)
    for ax, (name, (x, s, p, tb, yb)) in zip(axes[1:], curves.items()):
        ax.plot(AGES, s, color=C["S"], ls="--", lw=2, label="S* (equilibrium)")
        ax.plot(AGES, p, color=C["P"], ls="--", lw=2, label="P* (equilibrium)")
        ax.plot(tb, yb[0], color=C["S"], lw=1.6, alpha=0.8, label="S, patient from birth")
        ax.plot(tb, yb[1], color=C["P"], lw=1.6, alpha=0.8, label="P, patient from birth")
        ax.scatter(obs_b.age, obs_b.S, color=C["S"], s=40, zorder=5, label="observed mean S by band")
        ax.scatter(obs_b.age, obs_b.P, color=C["P"], s=40, zorder=5, label="observed mean P by band")
        ax.set_ylim(0, 0.85)
        ax.set_title(name, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("Age (years)")
    axes[1].legend(fontsize=7, frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "logistic_alpha.png"), dpi=150, facecolor="white")
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
