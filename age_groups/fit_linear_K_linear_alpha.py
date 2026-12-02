"""
Option 2b: like option 2 (linear K(age), r fixed), but the competition coefficients are also
linear in age:

    alpha_sp(age) = a + b * age        alpha_ps(age) = c + d * age

    dS/dt = r_s S (1 - (S + alpha_sp(t) P) / K_s(t))
    dP/dt = r_p P (1 - (P + alpha_ps(t) S) / K_p(t))     t = age in years

K(age) and r are taken unchanged from age_groups/fit_linear_K_age.py (params.json); only
a, b, c, d are fitted, on the co-infected trajectories, by least squares (SLSQP, multi-start,
first start = option 2's constant alphas with zero slopes).

Constraints, checked on an age grid from 0 to 55 (every 0.25 y), because alpha now changes
with age:  0 <= alpha <= 20,  alpha_sp * alpha_ps < 1,  alpha_sp * K_p/K_s < 1,
alpha_ps * K_s/K_p < 1  (a positive, stable coexistence point at every age).

Compared with option 2 on the same samples:
    R2 vs mean, AIC (k = 2 vs 4 fitted parameters), dominance balanced accuracy and Cohen's kappa
    (all samples / co-infected / single-species), PA share by age band, equilibrium crossover,
    simulated crossover (702 runs, as analysis/simulate_trajectories.py).

Outputs (<RESULTS>/age_groups/linear_K_linear_alpha/):
    params.csv, params.json, compare.csv, band_pa_share.csv, simulation_crossovers.csv
    alphas_by_age.png, equilibrium_compare.png, pa_share_compare.png, simulation_timeseries.png

Usage (from the CF_Math folder; averaged table):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_linear_K_linear_alpha.py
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
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from fit_utils import RESULTS, coinfected_trajectories, load_data, write_json  # noqa: E402
from fit_linear_K_age import Kage  # noqa: E402

OUT = os.path.join(RESULTS, "age_groups", "linear_K_linear_alpha")
AGE_GRID = np.arange(0, 55.01, 0.25)
EPS = 1e-6
END_AGE = 55.0
C = {"S": "#eb6834", "P": "#2a78d6"}
INK, INK2, GRID, SURF = "#1d2420", "#52514e", "#e6e5e0", "#fcfcfb"
BANDS, BAND_LABELS = [0, 1, 18, 30, np.inf], ["<1", "1-18", "18-30", "30+"]


# ---------------- model ----------------
def alphas(x, age):
    age = np.asarray(age, float)
    return x[0] + x[1] * age, x[2] + x[3] * age


def simulate(x, r, K, t, y0):
    t_u, inv = np.unique(t, return_inverse=True)
    if len(t_u) == 1:
        return np.tile(np.array(y0, float)[:, None], len(t))

    def rhs(tt, y):
        S, P = max(y[0], 0), max(y[1], 0)
        asp, aps = alphas(x, tt)
        ks, kp = float(K.Ks(tt)), float(K.Kp(tt))
        return [r[0] * S * (1 - (S + asp * P) / ks), r[1] * P * (1 - (P + aps * S) / kp)]

    sol = solve_ivp(rhs, (t_u[0], t_u[-1]), y0, t_eval=t_u, method="LSODA")
    if not sol.success or sol.y.shape[1] != len(t_u) or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y[:, inv]


def equilibrium(x, K, age):
    asp, aps = alphas(x, age)
    ks, kp = K.Ks(age), K.Kp(age)
    den = 1 - asp * aps
    return np.maximum((ks - asp * kp) / den, 0), np.maximum((kp - aps * ks) / den, 0)


def loss(x, r, K, trajs):
    tot = 0.0
    for t, S, P in trajs:
        y = simulate(x, r, K, t, [S[0], P[0]])
        if y is None:
            return 1e10
        tot += np.sum((S - y[0]) ** 2) + np.sum((P - y[1]) ** 2)
    return tot


def cons_values(x, K):
    asp, aps = alphas(x, AGE_GRID)
    ks, kp = K.Ks(AGE_GRID), K.Kp(AGE_GRID)
    return np.concatenate([asp, aps, 20 - asp, 20 - aps, (1 - EPS) - asp * aps,
                           (1 - EPS) - asp * kp / ks, (1 - EPS) - aps * ks / kp])


def feasible(x, K):
    return bool(np.all(cons_values(x, K) >= -1e-9))


def fit(trajs, r, K, x_const, n_starts, seed):
    rng = np.random.default_rng(seed)
    starts = [np.array([x_const[0], 0, x_const[1], 0])]
    while len(starts) < n_starts:
        x = np.array([rng.uniform(0, 1), rng.uniform(-0.02, 0.02), rng.uniform(0, 1), rng.uniform(-0.02, 0.02)])
        if feasible(x, K):
            starts.append(x)
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(loss, x0, args=(r, K, trajs), method="SLSQP",
                           constraints=[{"type": "ineq", "fun": cons_values, "args": (K,)}],
                           options={"maxiter": 200})
        key = (not feasible(res.x, K), res.fun)
        if best is None or key < best[0]:
            best = (key, res)
    return best[1].x, float(best[1].fun), feasible(best[1].x, K)


# ---------------- scoring ----------------
def trajectories(df, mode):
    out = []
    for _k, g in df.groupby(["dataset", "subject"], sort=False):
        both = (g.state == "both").to_numpy()
        if not both.any():
            continue
        g = g[both] if mode == "coinfected" else g.iloc[int(np.argmax(both)):]
        if len(g) >= 3:
            out.append((g.age_years.to_numpy(), g.S.to_numpy(), g.P.to_numpy()))
    return out


def r2_aic(x, r, K, trajs, k):
    S, P, Sh, Ph = [], [], [], []
    for t, s, p in trajs:
        y = simulate(x, r, K, t, [s[0], p[0]])
        S.append(s[1:]); P.append(p[1:]); Sh.append(y[0][1:]); Ph.append(y[1][1:])
    S, P, Sh, Ph = map(np.concatenate, (S, P, Sh, Ph))
    sse = np.sum((S - Sh) ** 2) + np.sum((P - Ph) ** 2)
    sst = np.sum((S - S.mean()) ** 2) + np.sum((P - P.mean()) ** 2)
    n = len(S)
    return {"n_scored": n, "SSE": sse, "R2_vs_mean": 1 - sse / sst, "AIC": n * np.log(sse / n) + 2 * k}


def dominance(obs, pred):
    tpr = (pred[obs == 1] == 1).mean()
    tnr = (pred[obs == 0] == 0).mean()
    return {"accuracy": (obs == pred).mean(), "balanced_accuracy": (tpr + tnr) / 2,
            "cohen_kappa": cohen_kappa_score(obs, pred)}


def crossovers(x, K):
    ages = np.linspace(0.01, END_AGE, 55001)
    s, p = equilibrium(x, K, ages)
    d = p - s
    idx = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
    return [float(ages[i + 1]) for i in idx]


def simulate_runs(x, r, K, start_ages=(0.1, 1, 2, 5, 10, 15, 20, 25, 30), n_grid=12):
    grid = np.linspace(0.01, 0.95, n_grid)
    rows, runs = [], []
    for a0 in start_ages:
        t_eval = np.unique(np.clip(np.r_[a0 + np.geomspace(1e-3, 1, 300) - 1e-3,
                                          np.arange(a0 + 1, END_AGE, 0.01), END_AGE], a0, END_AGE))
        for S0 in grid:
            for P0 in grid:
                if S0 + P0 > 1:
                    continue
                y = simulate(x, r, K, t_eval, [S0, P0])
                d = y[1] - y[0]
                up = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
                if d[-1] <= 0:
                    cx, kind = np.nan, "SA-dominant at end"
                elif len(up) == 0:
                    cx, kind = np.nan, "PA-dominant throughout"
                else:
                    cx, kind = float(t_eval[up[-1] + 1]), "crossed"
                rows.append({"start_age": a0, "S0": S0, "P0": P0, "crossover_age": cx, "outcome": kind})
                runs.append((a0, t_eval, y))
    return pd.DataFrame(rows), runs


# ---------------- main ----------------
def style(ax):
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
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

    fits, comp, bands = {}, [], []
    for mode in ("full", "coinfected"):
        c = j["alphas"][f"constant_all_{mode}"]
        x2 = np.array([c["alpha_sp"], 0, c["alpha_ps"], 0])
        x, sse, ok = fit(coinfected_trajectories(df, mode, 3), r, K, (c["alpha_sp"], c["alpha_ps"]),
                         args.starts, args.seed)
        fits[mode] = {"option 2 (constant alpha)": x2, "option 2b (linear alpha)": x}
        print(f"{mode}: a={x[0]:.4f} b={x[1]:+.5f} c={x[2]:.4f} d={x[3]:+.5f}  feasible={ok}  "
              f"({time.time() - t0:.0f}s)")
        tr = trajectories(df, mode)
        sets = {"all with PA or SA": df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)],
                "co-infected only": df[(df.state == "both") & (df.S + df.P > 0.02)],
                "single-species only": df[df.state.isin(["PA", "SA"]) & (df.S + df.P > 0.02)]}
        for name, xx in fits[mode].items():
            k = 2 if name.startswith("option 2 (") else 4
            asp0, aps0 = alphas(xx, 0)
            asp55, aps55 = alphas(xx, 55)
            row = {"mode": mode, "model": name, "alpha_sp_age0": float(asp0), "alpha_sp_age55": float(asp55),
                   "alpha_ps_age0": float(aps0), "alpha_ps_age55": float(aps55),
                   "equilibrium_crossover": ", ".join(f"{v:.1f}" for v in crossovers(xx, K)) or "none",
                   **r2_aic(xx, r, K, tr, k)}
            for sname, d in sets.items():
                a = d.age_years.to_numpy()
                s, p = equilibrium(xx, K, a)
                dm = dominance((d.P > d.S).astype(int).to_numpy(), (p > s).astype(int))
                row[f"BA [{sname}]"] = dm["balanced_accuracy"]
                row[f"kappa [{sname}]"] = dm["cohen_kappa"]
            comp.append(row)
            d = sets["all with PA or SA"].copy()
            s, p = equilibrium(xx, K, d.age_years.to_numpy())
            d["D"], d["Dm"] = d.P / (d.S + d.P), p / np.clip(s + p, 1e-9, None)
            d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
            b = d.groupby("band", observed=True).agg(n=("D", "size"), D_obs=("D", "mean"), D_model=("Dm", "mean"))
            b.insert(0, "model", name)
            b.insert(0, "mode", mode)
            bands.append(b.reset_index())
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(OUT, "compare.csv"), index=False)
    pd.concat(bands).to_csv(os.path.join(OUT, "band_pa_share.csv"), index=False)
    xb = fits["full"]["option 2b (linear alpha)"]
    pd.DataFrame([{"mode": m, "a (alpha_sp at 0)": f["option 2b (linear alpha)"][0],
                   "b (alpha_sp slope /y)": f["option 2b (linear alpha)"][1],
                   "c (alpha_ps at 0)": f["option 2b (linear alpha)"][2],
                   "d (alpha_ps slope /y)": f["option 2b (linear alpha)"][3]} for m, f in fits.items()]) \
        .to_csv(os.path.join(OUT, "params.csv"), index=False)
    write_json(os.path.join(OUT, "params.json"),
               {"r_s": r[0], "r_p": r[1], "K_linear": j["K_linear"],
                "linear_alpha": {m: list(map(float, f["option 2b (linear alpha)"])) for m, f in fits.items()}})

    # simulations (full-mode fit)
    cx, runs = simulate_runs(xb, r, K)
    cx.to_csv(os.path.join(OUT, "simulation_crossovers.csv"), index=False)
    summ = cx.groupby("start_age").agg(runs=("outcome", "size"),
                                       crossed=("outcome", lambda v: int((v == "crossed").sum())),
                                       crossover_median=("crossover_age", "median"),
                                       crossover_min=("crossover_age", "min"),
                                       crossover_max=("crossover_age", "max"))
    summ.to_csv(os.path.join(OUT, "simulation_crossover_summary.csv"))

    # ---- figures ----
    ages = np.linspace(0.05, 55, 500)
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURF)
    style(ax)
    for m, ls in (("full", "-"), ("coinfected", "--")):
        asp, aps = alphas(fits[m]["option 2b (linear alpha)"], ages)
        c = j["alphas"][f"constant_all_{m}"]
        ax.plot(ages, asp, color=C["S"], ls=ls, lw=2.2, label=f"α_sp(age), linear ({m})")
        ax.plot(ages, aps, color=C["P"], ls=ls, lw=2.2, label=f"α_ps(age), linear ({m})")
        if m == "full":
            ax.axhline(c["alpha_sp"], color=C["S"], lw=1, ls=":", label="α_sp, option 2 (constant)")
            ax.axhline(c["alpha_ps"], color=C["P"], lw=1, ls=":", label="α_ps, option 2 (constant)")
    ax.set_xlabel("Age (years)", color=INK2)
    ax.set_ylabel("Competition coefficient", color=INK2)
    ax.set_title("Fitted competition coefficients vs age", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "alphas_by_age.png"), dpi=150, facecolor=SURF)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURF)
    style(ax)
    for name, ls in (("option 2 (constant alpha)", ":"), ("option 2b (linear alpha)", "-")):
        s, p = equilibrium(fits["full"][name], K, ages)
        ax.plot(ages, s, color=C["S"], ls=ls, lw=2.4, label=f"S*, {name}")
        ax.plot(ages, p, color=C["P"], ls=ls, lw=2.4, label=f"P*, {name}")
    obs = pd.concat([pd.DataFrame({"age": t, "S": S, "P": P}) for t, S, P in coinfected_trajectories(df, "full", 3)])
    obs["bin"] = pd.cut(obs.age, [0, 1, 6, 12, 18, 25, 35, 60], right=False)
    g = obs.groupby("bin", observed=True).agg(age=("age", "median"), S=("S", "mean"), P=("P", "mean"), n=("S", "size"))
    for sp in ("S", "P"):
        ax.scatter(g.age, g[sp], s=np.clip(g.n, 15, 200), color=C[sp], alpha=0.35, edgecolor=C[sp],
                   label=f"observed mean {sp}")
    ax.set_xlabel("Age (years)", color=INK2)
    ax.set_ylabel("Relative abundance", color=INK2)
    ax.set_ylim(0, 0.85)
    ax.set_xlim(0, 55)
    ax.set_title("Equilibrium vs age: constant vs linear alpha", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "equilibrium_compare.png"), dpi=150, facecolor=SURF)
    plt.close(fig)

    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)].copy()
    d["D"] = d.P / (d.S + d.P)
    pm = d.groupby("pid").agg(age=("age_years", "mean"), D=("D", "mean"), n=("D", "size"))
    d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
    bm = d.groupby("band", observed=True).agg(age=("age_years", "median"), D=("D", "mean"))
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURF)
    style(ax)
    ax.scatter(pm.age, pm.D, s=np.clip(pm.n * 3, 8, 90), color="#9aa39e", alpha=0.5, edgecolor="none",
               label="patient mean PA share")
    ax.plot(bm.age, bm.D, "s", color=INK, ms=9, label="observed band mean")
    for name, col, ls in (("option 2 (constant alpha)", "#14805f", ":"), ("option 2b (linear alpha)", "#8a5cd1", "-")):
        s, p = equilibrium(fits["full"][name], K, ages)
        ax.plot(ages, p / np.clip(s + p, 1e-9, None), color=col, ls=ls, lw=2.6, label=name)
    ax.axhline(0.5, color=INK2, lw=0.8)
    ax.set_xlabel("Age (years)", color=INK2)
    ax.set_ylabel("PA share  P / (S + P)", color=INK2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, 55)
    ax.set_title("PA share vs age: constant vs linear alpha", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pa_share_compare.png"), dpi=150, facecolor=SURF)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), facecolor=SURF, sharey=True)
    for ax, a0 in zip(axes, (0.1, 5, 15, 25)):
        style(ax)
        for st, t, y in runs:
            if st == a0:
                ax.plot(t, y[0], color=C["S"], lw=0.7, alpha=0.25)
                ax.plot(t, y[1], color=C["P"], lw=0.7, alpha=0.25)
        aa = np.linspace(a0, END_AGE, 300)
        s, p = equilibrium(xb, K, aa)
        ax.plot(aa, s, color=C["S"], lw=2.6, ls="--")
        ax.plot(aa, p, color=C["P"], lw=2.6, ls="--")
        ax.set_xlim(a0, END_AGE)
        ax.set_ylim(0, 1)
        ax.set_title(f"Start at age {a0:g}", loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("Age (years)", color=INK2)
    axes[0].set_ylabel("Relative abundance", color=INK2)
    fig.suptitle("Option 2b (linear alpha): simulated runs (thin) and equilibrium (dashed)", x=0.01, ha="left",
                 fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "simulation_timeseries.png"), dpi=130, facecolor=SURF)
    plt.close(fig)

    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(comp.T.to_string())
        print(pd.concat(bands).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(summ.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
