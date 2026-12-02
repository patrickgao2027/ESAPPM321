"""
Staged fit with carrying capacity as a linear function of age (option B).

    K      K_s(age) = b0_s + b1_s * age,  K_p(age) = b0_p + b1_p * age
           from carrying_capacity/find_K_by_age.py (least squares on per-patient single-species
           peaks; results/carrying_capacity/K_by_age.json). Fixed, never refitted here.
    r      default (--r-source coinfected): r_s, r_p fitted with the alphas on the co-infected
           trajectories by age_groups/refit_r_coinfected.py (full mode), then held fixed here.
           --r-source stretches: the first version, one logistic r per species refitted on the
           single-species stretches with each stretch using K at its own mean age.
    alpha  fitted on co-infected trajectories with K(age) and r fixed. Model (t = age in years):
               dS/dt = r_s S (1 - (S + a_sp P) / K_s(t))
               dP/dt = r_p P (1 - (P + a_ps S) / K_p(t))
           Two versions:
               constant  one (a_sp, a_ps) for all ages
               split     one pair for pediatric (< 18) and one for adult (>= 18); trajectories are
                         split at 18, as in age_groups/fit_by_age_group.py
           Constraints as always: 0 <= alpha <= 20, a_sp * a_ps < 1, and a positive coexistence
           point at every age in the group (checked at the group's youngest and oldest age,
           where the K ratio is most extreme because K_p/K_s rises monotonically with age).

Scores (scored samples = every sample after a trajectory's first):
    R2 vs mean, R2_S, R2_P, R2_vs_eq (prediction = S*(age), P*(age) at each sample's age),
    R2_persist (first value carried forward). "split, combined" pools pediatric and adult.

Outputs (results/age_groups/linear_K/):
    params.csv          one row per version x group x mode
    r_refit.csv         r with K(age) vs the constant-K r
    equilibrium_by_age.csv / .png   S*(age), P*(age) for each version vs observed means
    params.json

Usage (from the CF_Math folder):
    python age_groups/fit_linear_K_age.py
    python age_groups/fit_linear_K_age.py --starts 16
"""

import argparse
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
for sub in ("model", "growth_rates"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize, minimize_scalar  # noqa: E402

from fit_utils import (DATA_PATH, RESULTS, coinfected_trajectories, load_data,  # noqa: E402
                       single_species_stretches, write_json)
from fit_growth_rates import R_MAX, R_MIN, predict_logistic  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "age_groups", "linear_K")
K_JSON_AGE = os.path.join(RESULTS, "carrying_capacity", "K_by_age.json")
MODES = ("coinfected", "full")
GROUPS = {"pediatric": (0, 18), "adult": (18, np.inf)}
BOUNDS = [(0, 20), (0, 20)]
EPS = 1e-6
K_FLOOR = 1e-3


class Kage:
    def __init__(self, path=K_JSON_AGE):
        lin = json.load(open(path))["linear"]
        self.s0, self.s1 = lin["K_s"]["b0"], lin["K_s"]["b1"]
        self.p0, self.p1 = lin["K_p"]["b0"], lin["K_p"]["b1"]

    def Ks(self, a):
        return np.maximum(self.s0 + self.s1 * np.asarray(a, float), K_FLOOR)

    def Kp(self, a):
        return np.maximum(self.p0 + self.p1 * np.asarray(a, float), K_FLOOR)


# ---------------- r ----------------
def fit_r(df, K):
    out = []
    for sp, kf, name in (("PA", K.Kp, "r_p"), ("SA", K.Ks, "r_s")):
        st = [s for s in single_species_stretches(df, sp, 3) if np.ptp(s["t"]) > 0]
        Kj = [float(kf(s["t"].mean())) for s in st]
        f = lambda lg: sum(np.sum((s["N"] - predict_logistic(np.exp(lg), k, s)) ** 2) for s, k in zip(st, Kj))
        grid = np.linspace(np.log(R_MIN), np.log(R_MAX), 241)
        i = int(np.argmin([f(g) for g in grid]))
        res = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 240)]), method="bounded")
        r = float(np.exp(res.x))
        out.append({"species": sp, "param": name, "r_linear_K": r, "n_stretches": len(st),
                    "K_range_used": f"{min(Kj):.3f}-{max(Kj):.3f}", "sse": float(res.fun),
                    "at_bound": bool(np.isclose(r, R_MIN, rtol=1e-3) or np.isclose(r, R_MAX, rtol=1e-3))})
    return pd.DataFrame(out)


# ---------------- model ----------------
def simulate(r_s, r_p, a_sp, a_ps, K, t, y0):
    t_u, inv = np.unique(t, return_inverse=True)
    if len(t_u) == 1:
        return np.tile(np.array(y0, float)[:, None], len(t))

    def rhs(tt, y):
        S, P = max(y[0], 0), max(y[1], 0)
        ks, kp = K.Ks(tt), K.Kp(tt)
        return [r_s * S * (1 - (S + a_sp * P) / ks), r_p * P * (1 - (P + a_ps * S) / kp)]

    sol = solve_ivp(rhs, (t_u[0], t_u[-1]), y0, t_eval=t_u, method="LSODA")
    if not sol.success or sol.y.shape[1] != len(t_u) or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y[:, inv]


def equilibrium(a, a_sp, a_ps, K):
    ks, kp = K.Ks(a), K.Kp(a)
    den = 1 - a_sp * a_ps
    return (ks - a_sp * kp) / den, (kp - a_ps * ks) / den


def loss(x, r, K, trajs):
    tot = 0.0
    for t, S, P in trajs:
        y = simulate(r[0], r[1], x[0], x[1], K, t, [S[0], P[0]])
        if y is None:
            return 1e10
        tot += np.sum((S - y[0]) ** 2) + np.sum((P - y[1]) ** 2)
    return tot


def limits(trajs, K):
    ages = np.concatenate([t for t, _S, _P in trajs])
    lo, hi = ages.min(), ages.max()
    # a_sp * Kp/Ks < 1 tightest where Kp/Ks is largest; a_ps * Ks/Kp < 1 where Ks/Kp is largest
    ratio = K.Kp(np.array([lo, hi])) / K.Ks(np.array([lo, hi]))
    return 1 / ratio.max(), ratio.min(), (lo, hi)


def fit_alpha(trajs, r, K, n_starts, seed):
    sp_max, ps_max, _ = limits(trajs, K)
    cons = [{"type": "ineq", "fun": lambda x: (1 - EPS) - x[0] * x[1]},
            {"type": "ineq", "fun": lambda x: (1 - EPS) * sp_max - x[0]},
            {"type": "ineq", "fun": lambda x: (1 - EPS) * ps_max - x[1]}]
    rng = np.random.default_rng(seed)
    starts = [[0.5 * min(sp_max, 1), 0.5 * min(ps_max, 1)]]
    while len(starts) < n_starts:
        x = [rng.uniform(0, min(sp_max, 20)), rng.uniform(0, min(ps_max, 20))]
        if x[0] * x[1] < 1:
            starts.append(x)
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(loss, x0, args=(r, K, trajs), method="SLSQP", bounds=BOUNDS, constraints=cons,
                           options={"maxiter": 100})
        ok = res.x[0] * res.x[1] < 1 and res.x[0] < sp_max and res.x[1] < ps_max
        key = (not ok, res.fun)
        if best is None or key < best[0]:
            best = (key, res)
    return float(best[1].x[0]), float(best[1].x[1]), not best[0][0]


def scores(trajs, r, a, K):
    S_all, P_all, Sh, Ph, Se, Pe, carry = [], [], [], [], [], [], 0.0
    for t, S, P in trajs:
        y = simulate(r[0], r[1], a[0], a[1], K, t, [S[0], P[0]])
        s_eq, p_eq = equilibrium(t, a[0], a[1], K)
        S_all.append(S[1:]); P_all.append(P[1:]); Sh.append(y[0][1:]); Ph.append(y[1][1:])
        Se.append(s_eq[1:]); Pe.append(p_eq[1:])
        carry += np.sum((S[1:] - S[0]) ** 2) + np.sum((P[1:] - P[0]) ** 2)
    return {k: np.concatenate(v) for k, v in
            {"S": S_all, "P": P_all, "Sh": Sh, "Ph": Ph, "Se": Se, "Pe": Pe}.items()}, carry


def r2(parts_list):
    c = {k: np.concatenate([p[0][k] for p in parts_list]) for k in parts_list[0][0]}
    carry = sum(p[1] for p in parts_list)
    sst_S, sst_P = np.sum((c["S"] - c["S"].mean()) ** 2), np.sum((c["P"] - c["P"].mean()) ** 2)
    sse_S, sse_P = np.sum((c["S"] - c["Sh"]) ** 2), np.sum((c["P"] - c["Ph"]) ** 2)
    eq = np.sum((c["S"] - c["Se"]) ** 2) + np.sum((c["P"] - c["Pe"]) ** 2)
    return {"n_scored": len(c["S"]), "R2": 1 - (sse_S + sse_P) / (sst_S + sst_P),
            "R2_S": 1 - sse_S / sst_S, "R2_P": 1 - sse_P / sst_P,
            "R2_vs_eq": 1 - (sse_S + sse_P) / eq, "R2_eq_vs_mean": 1 - eq / (sst_S + sst_P),
            "R2_persist": 1 - carry / (sst_S + sst_P), "sse": sse_S + sse_P,
            "obs_mean_S": c["S"].mean(), "obs_mean_P": c["P"].mean()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default=DATA_PATH)
    p.add_argument("--r-source", choices=["coinfected", "stretches"], default="coinfected",
                   help="coinfected (default): r_s, r_p from age_groups/refit_r_coinfected.py (full mode), "
                        "fitted with the alphas on the co-infected trajectories; stretches: the first version, "
                        "a logistic fit to single-species stretches")
    args = p.parse_args()
    t0 = time.time()

    K = Kage()
    df = load_data(args.data)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"K_s(age) = {K.s0:.4f} {K.s1:+.5f}*age   K_p(age) = {K.p0:.4f} {K.p1:+.5f}*age")

    rt = fit_r(df, K)
    rt["r_constant_K"] = [json.load(open(os.path.join(RESULTS, "growth_rates", "r_selected.json")))[k]
                          for k in rt.param]
    r_st = (float(rt.set_index("param").at["r_s", "r_linear_K"]), float(rt.set_index("param").at["r_p", "r_linear_K"]))
    if args.r_source == "coinfected":
        q = json.load(open(os.path.join(RESULTS, "r_refit_coinfected", "params.json")))["full"]
        r = (float(q["r_s"]), float(q["r_p"]))
        rt["r_coinfected_trajectories"] = [r[0] if k == "r_s" else r[1] for k in rt.param]
    else:
        r = r_st
    rt["r_used"] = [r[0] if k == "r_s" else r[1] for k in rt.param]
    rt.to_csv(os.path.join(OUT_DIR, "r_refit.csv"), index=False)
    print(rt.to_string(index=False))
    print(f"r used ({args.r_source}): r_s = {r[0]:.4f}, r_p = {r[1]:.4f}")

    rows, params = [], {}
    for mode in MODES:
        # constant alpha, all ages
        trajs = coinfected_trajectories(df, mode, 3)
        a_sp, a_ps, ok = fit_alpha(trajs, r, K, args.starts, args.seed)
        _sp, _ps, (lo, hi) = limits(trajs, K)
        sc = r2([scores(trajs, r, (a_sp, a_ps), K)])
        rows.append({"version": "constant alpha", "group": "all", "mode": mode, "r_s": r[0], "r_p": r[1],
                     "alpha_sp": a_sp, "alpha_ps": a_ps, "feasible": ok, "age_lo": lo, "age_hi": hi,
                     "n_patients": len(trajs), **sc})
        params[f"constant_all_{mode}"] = {"alpha_sp": a_sp, "alpha_ps": a_ps}
        # split alpha
        parts = []
        for g, (glo, ghi) in GROUPS.items():
            dg = df[(df.age_years >= glo) & (df.age_years < ghi)]
            tg = coinfected_trajectories(dg, mode, 3)
            a_sp, a_ps, ok = fit_alpha(tg, r, K, args.starts, args.seed)
            _sp, _ps, (lo, hi) = limits(tg, K)
            pt = scores(tg, r, (a_sp, a_ps), K)
            parts.append(pt)
            rows.append({"version": "split alpha", "group": g, "mode": mode, "r_s": r[0], "r_p": r[1],
                         "alpha_sp": a_sp, "alpha_ps": a_ps, "feasible": ok, "age_lo": lo, "age_hi": hi,
                         "n_patients": len(tg), **r2([pt])})
            params[f"split_{g}_{mode}"] = {"alpha_sp": a_sp, "alpha_ps": a_ps}
        rows.append({"version": "split alpha", "group": "combined", "mode": mode, "r_s": r[0], "r_p": r[1],
                     "n_patients": rows[-1]["n_patients"] + rows[-2]["n_patients"], **r2(parts)})
        print(f"  {mode} done ({time.time() - t0:.0f}s)")

    tab = pd.DataFrame(rows)
    # equilibrium at representative ages
    for a in (0.5, 10, 25, 40):
        s, pp = [], []
        for row in tab.itertuples():
            if pd.isna(row.alpha_sp) or not (row.age_lo - 1 <= a <= row.age_hi + 1 or row.group == "all"):
                s.append(np.nan); pp.append(np.nan); continue
            e = equilibrium(np.array([a]), row.alpha_sp, row.alpha_ps, K)
            s.append(float(e[0][0])); pp.append(float(e[1][0]))
        tab[f"S*({a:g})"], tab[f"P*({a:g})"] = s, pp
    tab.to_csv(os.path.join(OUT_DIR, "params.csv"), index=False)
    write_json(os.path.join(OUT_DIR, "params.json"),
               {"K_linear": {"K_s": [K.s0, K.s1], "K_p": [K.p0, K.p1]}, "r_s": r[0], "r_p": r[1],
                "r_source": args.r_source, "alphas": params})
    show = ["version", "group", "mode", "alpha_sp", "alpha_ps", "n_patients", "n_scored", "R2", "R2_vs_eq",
            "R2_eq_vs_mean", "R2_persist", "S*(0.5)", "P*(0.5)", "S*(10)", "P*(10)", "S*(25)", "P*(25)", "S*(40)", "P*(40)"]
    with pd.option_context("display.width", 260):
        print(tab[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    plot_eq(df, tab, K, os.path.join(OUT_DIR, "equilibrium_by_age.png"))
    print(f"Saved to {OUT_DIR}  ({time.time() - t0:.0f}s)")


def plot_eq(df, tab, K, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"P": "#2a78d6", "S": "#eb6834"}
    INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"
    bins = [0, 1, 6, 12, 18, 25, 35, 60]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURF, sharey=True)
    for ax, mode in zip(axes, MODES):
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        # observed: co-infected samples (mode-consistent) binned by age
        obs = []
        for t, S, P in coinfected_trajectories(df, mode, 3):
            obs.append(pd.DataFrame({"age": t, "S": S, "P": P}))
        obs = pd.concat(obs)
        obs["bin"] = pd.cut(obs.age, bins, right=False)
        g = obs.groupby("bin", observed=True).agg(age=("age", "median"), S=("S", "mean"), P=("P", "mean"),
                                                  n=("S", "size"))
        for sp in ("S", "P"):
            ax.scatter(g.age, g[sp], s=np.clip(g.n, 15, 150), color=C[sp], alpha=0.35, edgecolor=C[sp],
                       label=f"observed mean {sp} (size = n)")
        ages = np.linspace(0.05, 55, 400)
        row = tab[(tab.version == "constant alpha") & (tab["mode"] == mode)].iloc[0]
        s, p = equilibrium(ages, row.alpha_sp, row.alpha_ps, K)
        ax.plot(ages, s, color=C["S"], ls=":", lw=1.8, label="S*, constant alpha")
        ax.plot(ages, p, color=C["P"], ls=":", lw=1.8, label="P*, constant alpha")
        for gname, (glo, ghi) in GROUPS.items():
            row = tab[(tab.version == "split alpha") & (tab["mode"] == mode) & (tab.group == gname)].iloc[0]
            a = ages[(ages >= glo) & (ages < min(ghi, 60))]
            s, p = equilibrium(a, row.alpha_sp, row.alpha_ps, K)
            ax.plot(a, s, color=C["S"], lw=2.4, label="S*, split alpha" if gname == "pediatric" else None)
            ax.plot(a, p, color=C["P"], lw=2.4, label="P*, split alpha" if gname == "pediatric" else None)
        ax.plot(ages, K.Ks(ages), color=C["S"], lw=1, alpha=0.5, ls="--", label="K_s(age)")
        ax.plot(ages, K.Kp(ages), color=C["P"], lw=1, alpha=0.5, ls="--", label="K_p(age)")
        ax.axvline(18, color=GRID, lw=1.5)
        ax.set_title(f"Equilibrium vs age, linear K(age), {mode} trajectories", loc="left", fontweight="bold",
                     fontsize=10)
        ax.set_xlabel("Age (years)", color=INK2)
        ax.set_ylim(0, 0.85)
    axes[0].set_ylabel("Relative abundance", color=INK2)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURF)


if __name__ == "__main__":
    main()
