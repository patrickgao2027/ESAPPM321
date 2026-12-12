"""
Fit r_s, r_p, alpha_sp, alpha_ps together on the co-infected trajectories (K(age) fixed), with SLSQP
from 7 starting points. Constraints: 0 <= alpha <= 20, alpha_sp*alpha_ps < 1, positive coexistence
point at every age, 0.01 <= r <= 50. The "full" result is the one in the report.
Output: <RESULTS>/r_refit_coinfected/ (params.json, dominance.csv, simulations).

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/refit_r_coinfected.py
"""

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

import fit_linear_K_age as flk  # noqa: E402
import simulate_trajectories as st  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "r_refit_coinfected")
EPS = 1e-6                          # keeps the alphas strictly inside the constraints
BANDS = [0, 1, 18, 30, np.inf]      # age bands (years) for the age-band-mean benchmark


def fit_all(trajs, K, start_alphas):
    """
    Fit x = (r_s, r_p, alpha_sp, alpha_ps) together by constrained least squares (SLSQP).

    Constraints:  alpha_sp*alpha_ps < 1,  alpha_sp < K_s/K_p and alpha_ps < K_p/K_s at every age
    in the data (so E* stays positive), 0.01 <= r <= 50 and 0 <= alpha <= 20 (box bounds).
    Returns the best feasible scipy result and the two alpha limits.
    """
    sp_max, ps_max, _ = flk.limits(trajs, K)
    # flk.loss takes (alphas, rs, ...), so split x into its alpha and r parts.
    obj = lambda x: flk.loss(x[2:], x[:2], K, trajs)
    cons = [{"type": "ineq", "fun": lambda x: (1 - EPS) - x[2] * x[3]},
            {"type": "ineq", "fun": lambda x: (1 - EPS) * sp_max - x[2]},
            {"type": "ineq", "fun": lambda x: (1 - EPS) * ps_max - x[3]}]
    bounds = [(0.01, 50), (0.01, 50), (0, 20), (0, 20)]
    # Starting points: four r values with the earlier alphas, plus three spread-out guesses.
    a0 = [min(start_alphas[0], 0.95 * sp_max), min(start_alphas[1], 0.95 * ps_max)]
    starts = [[r, r, *a0] for r in (0.3, 1.0, 3.0, 8.0)] + [[1.0, 1.0, 0.5 * sp_max, 0.5 * ps_max],
                                                             [2.0, 0.5, 0.1, 0.2], [0.5, 2.0, 0.2, 0.1]]
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200})
        ok = res.x[2] * res.x[3] < 1 and res.x[2] < sp_max and res.x[3] < ps_max
        print(f"    start {np.round(x0, 3)} -> {np.round(res.x, 4)}  SSE {res.fun:.3f}  {'ok' if ok else 'infeasible'}",
              flush=True)
        if ok and (best is None or res.fun < best.fun):
            best = res
    return best, sp_max, ps_max


def scores(trajs, r, a, K):
    """
    Goodness of fit on the trajectories (all samples after each patient's first):
        SSE                    summed squared error of the model
        R2_vs_mean             1 - SSE / error of predicting the overall mean
        R2_vs_ageband_means    1 - SSE / error of predicting each age band's mean
        R2_persistence         1 - error of carrying each patient's first value forward / error of the mean
    """
    parts, carry = flk.scores(trajs, r, a, K)
    c = parts
    sst = np.sum((c["S"] - c["S"].mean()) ** 2) + np.sum((c["P"] - c["P"].mean()) ** 2)
    sse = np.sum((c["S"] - c["Sh"]) ** 2) + np.sum((c["P"] - c["Ph"]) ** 2)
    ages = np.concatenate([t[1:] for t, _S, _P in trajs])
    band = pd.cut(ages, BANDS, right=False)
    d = pd.DataFrame({"S": c["S"], "P": c["P"], "band": band})
    bm = d.groupby("band", observed=True)[["S", "P"]].transform("mean")
    ss_band = np.sum((d.S - bm.S) ** 2) + np.sum((d.P - bm.P) ** 2)
    return {"SSE": sse, "R2_vs_mean": 1 - sse / sst, "R2_vs_ageband_means": 1 - sse / ss_band,
            "R2_persistence": 1 - carry / sst, "n_scored": len(c["S"])}


def dominance(df, a, K):
    """
    How often the model picks the right dominant species.
    For every sample with SA or PA present (S + P > 0.02): observed label = PA-dominant if P > S;
    predicted label = PA-dominant if P*(age) > S*(age). Reports accuracy, balanced accuracy
    (mean of the hit rates for each class, so the more common class can't inflate it),
    for all such samples and co-infected ones only.
    """
    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)]
    rows = []
    for name, q in (("all samples with PA or SA", d), ("co-infected samples only", d[d.state == "both"])):
        obs = (q.P > q.S).astype(int).to_numpy()
        s, p = flk.equilibrium(q.age_years.to_numpy(), a[0], a[1], K)
        pred = (np.maximum(p, 0) > np.maximum(s, 0)).astype(int)
        tpr, tnr = (pred[obs == 1] == 1).mean(), (pred[obs == 0] == 0).mean()
        rows.append({"sample_set": name, "n": len(obs), "accuracy": (obs == pred).mean(),
                     "balanced_accuracy": (tpr + tnr) / 2})
    return rows


def simulate_runs(r, a, K, out_dir, label):
    """
    Grid of forward simulations with the fitted parameters: start ages 0.1-30 years crossed with a
    12 x 12 grid of starting (S0, P0) with S0 + P0 <= 1. Records when (if ever) P overtakes S for good
    and saves a summary table and figures. (The report's 78-patient simulation is done separately by
    analysis/simulate_trajectories.py.)
    """
    p = {"r_s": r[0], "r_p": r[1], "Ks": K.Ks, "Kp": K.Kp, "alphas": lambda age: (a[0], a[1]), "label": label}
    os.makedirs(out_dir, exist_ok=True)
    grid = np.linspace(0.01, 0.95, 12)
    starts = [0.1, 1, 2, 5, 10, 15, 20, 25, 30]
    runs, cx = [], []
    for a0 in starts:
        for S0 in grid:
            for P0 in grid:
                if S0 + P0 > 1:
                    continue
                t, y = st.simulate(p, a0, S0, P0)
                runs.append({"start_age": a0, "S0": S0, "P0": P0, "t": t, "y": y})
                age, kind = st.run_crossover(t, y)
                cx.append({"start_age": a0, "S0": S0, "P0": P0, "crossover_age": age, "outcome": kind})
    cx = pd.DataFrame(cx)
    summ = cx.groupby("start_age").agg(runs=("outcome", "size"),
                                       crossed=("outcome", lambda v: int((v == "crossed").sum())),
                                       PA_throughout=("outcome", lambda v: int((v == "PA-dominant throughout").sum())),
                                       SA_at_end=("outcome", lambda v: int((v == "SA-dominant at end").sum())),
                                       crossover_median=("crossover_age", "median"),
                                       crossover_min=("crossover_age", "min"),
                                       crossover_max=("crossover_age", "max"))
    summ.to_csv(os.path.join(out_dir, "crossover_summary.csv"))
    cx.to_csv(os.path.join(out_dir, "crossovers.csv"), index=False)
    st.plot_time(runs, p, [0.1, 5, 15, 25], os.path.join(out_dir, "timeseries.png"), zoom=False)
    st.plot_time(runs, p, [0.1, 5, 15, 25], os.path.join(out_dir, "first_year.png"), zoom=True)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=st.SURF)
    st.style(ax)
    v = cx.crossover_age.dropna()
    ax.hist(v, bins=np.arange(0, st.END_AGE + 0.25, 0.25), color=st.C["P"], alpha=0.8)
    for xc in st.equilibrium_crossover(p):
        ax.axvline(xc, color="#111", ls="--", lw=1.5, label=f"S* = P* at {xc:.1f} y")
    ax.set_xlabel("Age at which P overtakes S for good (years)", color=st.INK2)
    ax.set_ylabel("Runs", color=st.INK2)
    ax.set_title(f"Crossover ages over {len(cx)} runs", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "crossover_hist.png"), dpi=130, facecolor=st.SURF)
    plt.close(fig)
    return summ, st.equilibrium_crossover(p)


def main():
    """For each trajectory mode: fit r and alphas, compare with the earlier values, simulate, save."""
    t0 = time.time()
    df = load_data()
    K = flk.Kage()
    cur = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    os.makedirs(OUT, exist_ok=True)
    rows, dom, params = [], [], {}
    for mode in ("full", "coinfected"):
        trajs = coinfected_trajectories(df, mode, 3)
        ca = cur["alphas"][f"constant_all_{mode}"]
        r_cur, a_cur = (cur["r_s"], cur["r_p"]), (ca["alpha_sp"], ca["alpha_ps"])
        print(f"{mode}: {len(trajs)} trajectories", flush=True)
        res, sp_max, ps_max = fit_all(trajs, K, a_cur)
        r_new, a_new = tuple(res.x[:2]), tuple(res.x[2:])
        params[mode] = {"r_s": r_new[0], "r_p": r_new[1], "alpha_sp": a_new[0], "alpha_ps": a_new[1],
                        "alpha_sp_limit": sp_max, "alpha_ps_limit": ps_max}
        for label, r, a in (("current option 2 (r from stretches)", r_cur, a_cur),
                            ("r refitted on co-infected trajectories", r_new, a_new)):
            eqx = st.equilibrium_crossover({"Ks": K.Ks, "Kp": K.Kp, "alphas": lambda age, a=a: a})
            rows.append({"mode": mode, "version": label, "r_s": r[0], "r_p": r[1],
                         "settling_months_slowest": 12 / min(r), "alpha_sp": a[0], "alpha_ps": a[1],
                         "alpha_sp_at_limit": bool(a[0] > 0.999 * sp_max * (1 - EPS)),
                         "equilibrium_crossover": eqx[0] if eqx else np.nan,
                         "n_trajectories": len(trajs), **scores(trajs, r, a, K)})
            for d in dominance(df, a, K):
                dom.append({"mode": mode, "version": label, **d})
        lab = (f"r refitted ({mode}): r_s={r_new[0]:.2f}, r_p={r_new[1]:.2f}, "
               f"a_sp={a_new[0]:.3f}, a_ps={a_new[1]:.3f}")
        summ, eqx = simulate_runs(r_new, a_new, K, os.path.join(OUT, "simulations", mode), lab)
        print(f"  simulation ({mode}): equilibrium crossover {eqx}\n{summ.to_string(float_format=lambda x: f'{x:.2f}')}",
              flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "params.csv"), index=False)
    pd.DataFrame(dom).to_csv(os.path.join(OUT, "dominance.csv"), index=False)
    json.dump(params, open(os.path.join(OUT, "params.json"), "w"), indent=2)
    with pd.option_context("display.width", 250):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(pd.DataFrame(dom).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
