"""
Which competition regime do the data support? Option 2 (linear K(age), r fixed at the co-infected
refit, constant alphas) refitted under four sets of alpha constraints:

    coexistence        the usual constraints: alpha_sp*alpha_ps < 1 and a positive coexistence point
                       at every age in the data (this is option 2 as on the poster)
    bounds only        0 <= alpha <= 20, nothing else: what the data choose on their own
    PA stronger        alpha_sp >= alpha_ps, plus the coexistence constraints
    PA stronger, free  alpha_sp >= alpha_ps, bounds only

Lotka-Volterra outcome with K frozen at a given age (ratio = K_s/K_p):
    coexistence      alpha_sp < ratio  and alpha_ps < 1/ratio   one stable interior point
    PA excludes SA   alpha_sp > ratio  and alpha_ps < 1/ratio   (0, K_p) stable
    SA excludes PA   alpha_sp < ratio  and alpha_ps > 1/ratio   (K_s, 0) stable
    bistable         alpha_sp > ratio  and alpha_ps > 1/ratio   whoever is ahead wins (priority effect)

Scores: squared error on the co-infected trajectories (full mode, the same 798 samples as option 2),
balanced accuracy of "PA dominant" on the 1,635 samples with PA or SA, predicted two ways:
    equilibrium   the species ahead at the stable equilibrium (bistable ages left out)
    from birth    one simulated patient started at age 0.1 with S0 = 0.05 and P0 = 0.01 (SA first),
                  K changing with age; the species ahead at each sample's age

Profile: alpha_sp forced to 0.5, 1, 1.5, 2, 3, 5, 10 times alpha_ps (one scale fitted) to show how much
the fit cares which species is the stronger competitor.

Outputs (<RESULTS>/age_groups/alpha_regimes/): fits.csv, ratio_profile.csv, regimes_by_age.csv, regimes.png

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_alpha_regimes.py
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
from scipy.optimize import minimize, minimize_scalar  # noqa: E402

import fit_linear_K_age as flk  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "age_groups", "alpha_regimes")
EPS = 1e-6
AGES = np.arange(0, 55.01, 0.05)
STARTS = [(0.258, 0.350), (0.6, 0.3), (1.0, 0.5), (1.5, 0.8), (2.0, 2.0), (0.2, 1.5), (3.0, 0.3),
          (1.0, 1.0), (5.0, 5.0), (0.1, 0.1)]
REGIME_COLORS = {"coexistence": "#9ad0b5", "PA excludes SA": "#2a78d6", "SA excludes PA": "#eb6834",
                 "bistable": "#8a5cc2"}


def regime(a_sp, a_ps, K, ages):
    ratio = K.Ks(ages) / K.Kp(ages)
    pa_wins_inv, sa_wins_inv = a_sp > ratio, a_ps > 1 / ratio
    return np.select([~pa_wins_inv & ~sa_wins_inv, pa_wins_inv & ~sa_wins_inv,
                      ~pa_wins_inv & sa_wins_inv], ["coexistence", "PA excludes SA", "SA excludes PA"],
                     "bistable")


def eq_dominance(a_sp, a_ps, K, ages):
    """1 = PA ahead at the stable equilibrium, 0 = SA ahead, -1 = bistable (depends on who is ahead)."""
    reg = regime(a_sp, a_ps, K, ages)
    s, p = flk.equilibrium(ages, a_sp, a_ps, K)
    out = np.where(p > s, 1, 0)
    out = np.where(reg == "PA excludes SA", 1, out)
    out = np.where(reg == "SA excludes PA", 0, out)
    return np.where(reg == "bistable", -1, out)


def from_birth(r, a_sp, a_ps, K, S0=0.05, P0=0.01):
    def rhs(t, y):
        S, P = max(y[0], 0), max(y[1], 0)
        return [r[0] * S * (1 - (S + a_sp * P) / K.Ks(t)), r[1] * P * (1 - (P + a_ps * S) / K.Kp(t))]
    t = np.linspace(0.1, 55, 5000)
    sol = solve_ivp(rhs, (0.1, 55), [S0, P0], t_eval=t, method="LSODA", rtol=1e-8, atol=1e-10)
    return sol.t, sol.y


def bal_acc(obs, pred):
    m = pred >= 0
    obs, pred = obs[m], pred[m]
    tpr, tnr = (pred[obs == 1] == 1).mean(), (pred[obs == 0] == 0).mean()
    return (tpr + tnr) / 2, int(m.sum())


def fit(variant, r, K, trajs, sp_max, ps_max):
    cons = []
    if variant in ("coexistence", "PA stronger"):
        cons += [{"type": "ineq", "fun": lambda x: (1 - EPS) - x[0] * x[1]},
                 {"type": "ineq", "fun": lambda x: (1 - EPS) * sp_max - x[0]},
                 {"type": "ineq", "fun": lambda x: (1 - EPS) * ps_max - x[1]}]
    if variant.startswith("PA stronger"):
        cons += [{"type": "ineq", "fun": lambda x: x[0] - x[1]}]
    best = None
    for x0 in STARTS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(flk.loss, x0, args=(r, K, trajs), method="SLSQP", bounds=[(0, 20), (0, 20)],
                           constraints=cons, options={"maxiter": 200})
        ok = all(c["fun"](res.x) >= -1e-7 for c in cons)
        print(f"  {variant:18s} start {x0} -> ({res.x[0]:.4f}, {res.x[1]:.4f})  SSE {res.fun:.3f}"
              f"{'' if ok else '  infeasible'}", flush=True)
        if ok and (best is None or res.fun < best.fun):
            best = res
    return best


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    K = flk.Kage()
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    r = (j["r_s"], j["r_p"])
    trajs = coinfected_trajectories(df, "full", 3)
    sp_max, ps_max, (lo, hi) = flk.limits(trajs, K)
    print(f"r = {r}; {len(trajs)} trajectories, ages {lo:.2f}-{hi:.2f}; coexistence limits "
          f"alpha_sp < {sp_max:.4f}, alpha_ps < {ps_max:.4f}", flush=True)

    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)]
    obs, ages_d = (d.P > d.S).astype(int).to_numpy(), d.age_years.to_numpy()

    rows, reg_rows, sims = [], [], {}
    for variant in ("coexistence", "bounds only", "PA stronger", "PA stronger, free"):
        res = fit(variant, r, K, trajs, sp_max, ps_max)
        a_sp, a_ps = res.x
        reg = regime(a_sp, a_ps, K, AGES)
        spans = []
        for name in REGIME_COLORS:
            m = reg == name
            if m.any():
                spans.append(f"{name} {AGES[m].min():.1f}-{AGES[m].max():.1f}")
        s, p = flk.equilibrium(AGES, a_sp, a_ps, K)
        coex = reg == "coexistence"
        cross = AGES[1:][coex[1:] & coex[:-1] & (np.diff(np.sign(p - s)) > 0)]
        ba_eq, n_eq = bal_acc(obs, eq_dominance(a_sp, a_ps, K, ages_d))
        tb, yb = from_birth(r, a_sp, a_ps, K)
        sims[variant] = (tb, yb, a_sp, a_ps)
        pred_b = (np.interp(ages_d, tb, yb[1]) > np.interp(ages_d, tb, yb[0])).astype(int)
        ba_b, _ = bal_acc(obs, pred_b)
        up = np.where((np.diff(np.sign(yb[1] - yb[0])) > 0))[0]
        rows.append({"variant": variant, "alpha_sp (PA on SA)": a_sp, "alpha_ps (SA on PA)": a_ps,
                     "PA stronger?": bool(a_sp > a_ps), "product": a_sp * a_ps, "SSE": res.fun,
                     "regimes (age 0-55)": "; ".join(spans),
                     "equilibrium crossover": float(cross[0]) if len(cross) else np.nan,
                     "BA equilibrium": ba_eq, "n scored (non-bistable)": n_eq,
                     "patient from birth crosses at": float(tb[up[-1] + 1]) if len(up) else np.nan,
                     "BA from birth": ba_b})
        for name in REGIME_COLORS:
            m = reg == name
            reg_rows.append({"variant": variant, "regime": name, "years_of_0_55": float(m.sum() * 0.05)})
    # profile: force alpha_sp = ratio * alpha_ps and fit the one remaining scale (searched below the
    # bistable region, whose fits are much worse: SSE ~118-119)
    prof = []
    for rho in (0.5, 1, 1.5, 2, 3, 5, 10):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize_scalar(lambda a: flk.loss([rho * a, a], r, K, trajs), method="bounded",
                                  bounds=(0, min(0.8, 1 / rho)), options={"xatol": 1e-4})
        a_sp, a_ps = rho * res.x, res.x
        reg = regime(a_sp, a_ps, K, AGES)
        s, p = flk.equilibrium(AGES, a_sp, a_ps, K)
        coex = reg == "coexistence"
        cross = AGES[1:][coex[1:] & coex[:-1] & (np.diff(np.sign(p - s)) > 0)]
        tb, yb = from_birth(r, a_sp, a_ps, K)
        up = np.where((np.diff(np.sign(yb[1] - yb[0])) > 0))[0]
        exc = AGES[reg == "PA excludes SA"]
        prof.append({"alpha_sp / alpha_ps": rho, "alpha_sp": a_sp, "alpha_ps": a_ps, "SSE": res.fun,
                     "equilibrium crossover": float(cross[0]) if len(cross) else np.nan,
                     "patient from birth crosses at": float(tb[up[-1] + 1]) if len(up) else np.nan,
                     "PA excludes SA from age": float(exc.min()) if len(exc) else np.nan,
                     "BA equilibrium": bal_acc(obs, eq_dominance(a_sp, a_ps, K, ages_d))[0]})
        print(f"  ratio {rho}: {prof[-1]}", flush=True)
    pd.DataFrame(prof).to_csv(os.path.join(OUT, "ratio_profile.csv"), index=False)

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "fits.csv"), index=False)
    pd.DataFrame(reg_rows).to_csv(os.path.join(OUT, "regimes_by_age.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(tab.T.to_string())

    fig, axes = plt.subplots(len(sims), 1, figsize=(11, 2.6 * len(sims)), sharex=True, facecolor="white")
    for ax, (variant, (tb, yb, a_sp, a_ps)) in zip(axes, sims.items()):
        reg = regime(a_sp, a_ps, K, AGES)
        for name, col in REGIME_COLORS.items():
            m = reg == name
            if m.any():
                ax.fill_between(AGES, 0, 1, where=m, color=col, alpha=0.25, lw=0, label=f"regime: {name}")
        ax.plot(tb, yb[0], color="#eb6834", lw=2.2, label="S, patient from birth (SA first)")
        ax.plot(tb, yb[1], color="#2a78d6", lw=2.2, label="P, patient from birth")
        ax.set_ylim(0, 0.8)
        ax.set_title(f"{variant}:  α_sp = {a_sp:.2f} (PA on SA),  α_ps = {a_ps:.2f} (SA on PA)",
                     loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("Rel. abundance")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    axes[-1].set_xlabel("Age (years)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "regimes.png"), dpi=150, facecolor="white")
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
