"""
Test: can competition alone produce the SA -> PA transition?

K is held CONSTANT (median of the per-patient single-species peaks, the option 1 K), so the host
environment does not change with age. The competition coefficients change linearly with age instead:

    alpha_sp(age) and alpha_ps(age): straight lines, set by their values at the youngest and oldest
    age in the co-infected trajectories (4 numbers), clipped at the limits outside that range.

r_s, r_p and the 4 alpha end values are fitted together on the co-infected trajectories (full mode,
squared error, L-BFGS-B, several starts), the same data and error as age_groups/refit_r_coinfected.py.

Constraints (stable, positive coexistence at every age):
    alpha_ps(age) < K_p/K_s < 1/alpha_sp(age),  alphas >= 0
With K constant these are simple bounds on each end value; alpha_sp*alpha_ps < 1 then follows.
At equilibrium SA dominates when (1 + alpha_ps) K_s > (1 + alpha_sp) K_p, so a transition needs the
alphas to cross that line with age.

For comparison, the same fit with the alphas held constant over age (r refitted) is also run.

Outputs, in their own folder only (<RESULTS>/competition_driven/):
    params.csv, dominance.csv, band_pa_share.csv
    alphas_and_equilibrium.png     alpha(age) with the dominance line, and S*(age), P*(age)
    simulations/                   702-run simulation: timeseries.png, first_year.png, crossover_summary.csv

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python age_groups/fit_age_alpha_constK.py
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
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

import simulate_trajectories as st  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "competition_driven")
EPS = 1e-3
BANDS = [0, 1, 18, 30, np.inf]
BAND_LABELS = ["<1", "1-18", "18-30", "30+"]


def make_params(x, Ks, Kp, a_lo, a_hi):
    r_s, r_p, sp_lo, sp_hi, ps_lo, ps_hi = x
    sp_max, ps_max = Ks / Kp, Kp / Ks

    def alphas(age):
        f = np.clip((age - a_lo) / (a_hi - a_lo), 0, 1)
        return (float(np.clip(sp_lo + f * (sp_hi - sp_lo), 0, sp_max * (1 - EPS))),
                float(np.clip(ps_lo + f * (ps_hi - ps_lo), 0, ps_max * (1 - EPS))))
    return {"r_s": r_s, "r_p": r_p, "Ks": lambda a: Ks + 0 * np.asarray(a, float),
            "Kp": lambda a: Kp + 0 * np.asarray(a, float), "alphas": alphas}


def predict(p, t, y0):
    t_u, inv = np.unique(t, return_inverse=True)
    if len(t_u) == 1:
        return np.tile(np.array(y0, float)[:, None], len(t))
    sol = solve_ivp(st.rhs, (t_u[0], t_u[-1]), y0, t_eval=t_u, args=(p,), method="LSODA", rtol=1e-6, atol=1e-9)
    if not sol.success or sol.y.shape[1] != len(t_u):
        return None
    return sol.y[:, inv]


def sse(x, trajs, Ks, Kp, a_lo, a_hi):
    p = make_params(x, Ks, Kp, a_lo, a_hi)
    tot = 0.0
    for t, S, P in trajs:
        y = predict(p, t, [S[0], P[0]])
        if y is None:
            return 1e10
        tot += np.sum((S - y[0]) ** 2) + np.sum((P - y[1]) ** 2)
    return tot


def fit(trajs, Ks, Kp, a_lo, a_hi, tied):
    sp_max, ps_max = Ks / Kp * (1 - EPS), Kp / Ks * (1 - EPS)
    if tied:   # constant alphas: optimise (r_s, r_p, a_sp, a_ps)
        f = lambda z: sse([z[0], z[1], z[2], z[2], z[3], z[3]], trajs, Ks, Kp, a_lo, a_hi)
        bounds = [(0.01, 50), (0.01, 50), (0, sp_max), (0, ps_max)]
        starts = [[1, 1, 0.3 * sp_max, 0.5 * ps_max], [4, 4, 0.6 * sp_max, 0.3 * ps_max], [1, 1, 0.1, 0.9 * ps_max]]
        expand = lambda z: [z[0], z[1], z[2], z[2], z[3], z[3]]
    else:
        f = lambda z: sse(z, trajs, Ks, Kp, a_lo, a_hi)
        bounds = [(0.01, 50), (0.01, 50), (0, sp_max), (0, sp_max), (0, ps_max), (0, ps_max)]
        starts = [[1, 1, 0.1, 0.9 * sp_max, 0.9 * ps_max, 0.1],       # competition switches toward PA
                  [1, 1, 0.5 * sp_max, 0.5 * sp_max, 0.5 * ps_max, 0.5 * ps_max],
                  [4, 4, 0.1, 0.9 * sp_max, 0.9 * ps_max, 0.1],
                  [1, 1, 0.9 * sp_max, 0.1, 0.1, 0.9 * ps_max],       # the opposite direction
                  [0.3, 0.3, 0.2, 0.6 * sp_max, 0.7 * ps_max, 0.3]]
        expand = lambda z: list(z)
    best = None
    for z0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(f, z0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        print(f"    start {np.round(z0, 3)} -> {np.round(res.x, 4)}  SSE {res.fun:.3f}", flush=True)
        if best is None or res.fun < best.fun:
            best = res
    return expand(best.x), float(best.fun)


def eq_point(p, a):
    a_sp, a_ps = p["alphas"](a)
    Ks, Kp = float(p["Ks"](a)), float(p["Kp"](a))
    den = 1 - a_sp * a_ps
    return max((Ks - a_sp * Kp) / den, 0), max((Kp - a_ps * Ks) / den, 0)


def main():
    t0 = time.time()
    df = load_data()
    K = json.load(open(os.path.join(RESULTS, "carrying_capacity", "K_selected.json")))
    Ks, Kp = K["K_s"], K["K_p"]
    trajs = coinfected_trajectories(df, "full", 3)
    ages = np.concatenate([t for t, _S, _P in trajs])
    a_lo, a_hi = float(ages.min()), float(ages.max())
    os.makedirs(OUT, exist_ok=True)
    print(f"K_s = {Ks:.4f}, K_p = {Kp:.4f} (constant); limits: alpha_sp < {Ks / Kp:.3f}, alpha_ps < {Kp / Ks:.3f}; "
          f"ages {a_lo:.2f}-{a_hi:.2f}; {len(trajs)} trajectories", flush=True)

    S = np.concatenate([t[1][1:] for t in trajs])
    P = np.concatenate([t[2][1:] for t in trajs])
    sst = np.sum((S - S.mean()) ** 2) + np.sum((P - P.mean()) ** 2)
    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)].copy()
    d["D"] = d.P / (d.S + d.P)
    d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)

    rows, dom, bands, fitted = [], [], [], {}
    for name, tied in (("constant K, constant alpha", True), ("constant K, alpha linear in age", False)):
        print(name, flush=True)
        x, err = fit(trajs, Ks, Kp, a_lo, a_hi, tied)
        p = make_params(x, Ks, Kp, a_lo, a_hi)
        fitted[name] = (x, p)
        eqx = st.equilibrium_crossover(p)
        rows.append({"model": name, "r_s": x[0], "r_p": x[1],
                     "alpha_sp_youngest": x[2], "alpha_sp_oldest": x[3],
                     "alpha_ps_youngest": x[4], "alpha_ps_oldest": x[5],
                     "alpha_sp_limit": Ks / Kp, "alpha_ps_limit": Kp / Ks,
                     "equilibrium_crossover": ", ".join(f"{v:.1f}" for v in eqx) or "none",
                     "SSE": err, "R2_vs_mean": 1 - err / sst})
        for sname, q in (("all samples with PA or SA", d), ("co-infected samples only", d[d.state == "both"])):
            obs = (q.P > q.S).astype(int).to_numpy()
            e = np.array([eq_point(p, a) for a in q.age_years.to_numpy()])
            pred = (e[:, 1] > e[:, 0]).astype(int)
            tpr = (pred[obs == 1] == 1).mean()
            tnr = (pred[obs == 0] == 0).mean()
            dom.append({"model": name, "sample_set": sname, "n": len(obs), "accuracy": (obs == pred).mean(),
                        "balanced_accuracy": (tpr + tnr) / 2, "cohen_kappa": cohen_kappa_score(obs, pred)})
        e = np.array([eq_point(p, a) for a in d.age_years.to_numpy()])
        d[name] = e[:, 1] / np.clip(e.sum(axis=1), 1e-9, None)
        print(f"  done ({time.time() - t0:.0f}s)", flush=True)

    b = d.groupby("band", observed=True)[["D"] + list(fitted)].mean()
    b.insert(0, "n", d.groupby("band", observed=True).size())
    b = b.rename(columns={"D": "observed_D"})
    b.to_csv(os.path.join(OUT, "band_pa_share.csv"))
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "params.csv"), index=False)
    pd.DataFrame(dom).to_csv(os.path.join(OUT, "dominance.csv"), index=False)

    # figure: alphas vs age with the dominance line, and the equilibrium
    x, p = fitted["constant K, alpha linear in age"]
    ag = np.linspace(0.05, 55, 400)
    al = np.array([p["alphas"](a) for a in ag])
    eqs = np.array([eq_point(p, a) for a in ag])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=st.SURF)
    ax = axes[0]
    st.style(ax)
    ax.plot(ag, al[:, 0], color=st.C["P"], lw=2.4, label="α_sp(age): effect of PA on SA")
    ax.plot(ag, al[:, 1], color=st.C["S"], lw=2.4, label="α_ps(age): effect of SA on PA")
    # dominance line: SA dominates when alpha_sp < (1+alpha_ps) Ks/Kp - 1
    ax.plot(ag, (1 + al[:, 1]) * Ks / Kp - 1, color="#111", lw=1.2, ls="--",
            label="α_sp needed for PA to dominate: (1+α_ps)·K_s/K_p − 1")
    ax.axhline(Ks / Kp, color=st.C["P"], lw=0.8, ls=":", label=f"α_sp limit {Ks / Kp:.2f}")
    ax.axhline(Kp / Ks, color=st.C["S"], lw=0.8, ls=":", label=f"α_ps limit {Kp / Ks:.2f}")
    ax.set_xlabel("Age (years)", color=st.INK2)
    ax.set_ylabel("Competition coefficient", color=st.INK2)
    ax.set_title("Fitted competition vs age (K constant)", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    st.style(ax)
    ax.plot(ag, eqs[:, 0], color=st.C["S"], lw=2.6, label="S*")
    ax.plot(ag, eqs[:, 1], color=st.C["P"], lw=2.6, label="P*")
    ax.axhline(Ks, color=st.C["S"], lw=1, ls="--", alpha=0.6, label="K_s (constant)")
    ax.axhline(Kp, color=st.C["P"], lw=1, ls="--", alpha=0.6, label="K_p (constant)")
    obs = pd.concat([pd.DataFrame({"age": t, "S": s_, "P": p_}) for t, s_, p_ in trajs])
    obs["bin"] = pd.cut(obs.age, [0, 1, 6, 12, 18, 25, 35, 60], right=False)
    g = obs.groupby("bin", observed=True).agg(age=("age", "median"), S=("S", "mean"), P=("P", "mean"), n=("S", "size"))
    for sp in ("S", "P"):
        ax.scatter(g.age, g[sp], s=np.clip(g.n, 15, 200), color=st.C[sp], alpha=0.35, edgecolor=st.C[sp],
                   label=f"observed mean {sp}")
    ax.set_xlabel("Age (years)", color=st.INK2)
    ax.set_ylabel("Relative abundance", color=st.INK2)
    ax.set_ylim(0, 0.85)
    ax.set_title("Equilibrium vs age (K constant, α changing)", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "alphas_and_equilibrium.png"), dpi=140, facecolor=st.SURF)
    plt.close(fig)

    # simulation of the age-varying-alpha model
    sd = os.path.join(OUT, "simulations")
    os.makedirs(sd, exist_ok=True)
    p["label"] = (f"Constant K (K_s={Ks:.3f}, K_p={Kp:.3f}), r_s={x[0]:.2f}, r_p={x[1]:.2f}; "
                  f"α_sp {x[2]:.3f}→{x[3]:.3f}, α_ps {x[4]:.3f}→{x[5]:.3f}")
    grid = np.linspace(0.01, 0.95, 12)
    runs, cx = [], []
    for a0 in [0.1, 1, 2, 5, 10, 15, 20, 25, 30]:
        for S0 in grid:
            for P0 in grid:
                if S0 + P0 > 1:
                    continue
                t, y = st.simulate(p, a0, S0, P0)
                runs.append({"start_age": a0, "S0": S0, "P0": P0, "t": t, "y": y})
                age, kind = st.run_crossover(t, y)
                cx.append({"start_age": a0, "crossover_age": age, "outcome": kind})
    cx = pd.DataFrame(cx)
    summ = cx.groupby("start_age").agg(runs=("outcome", "size"),
                                       crossed=("outcome", lambda v: int((v == "crossed").sum())),
                                       PA_throughout=("outcome", lambda v: int((v == "PA-dominant throughout").sum())),
                                       SA_at_end=("outcome", lambda v: int((v == "SA-dominant at end").sum())),
                                       crossover_median=("crossover_age", "median"),
                                       crossover_min=("crossover_age", "min"),
                                       crossover_max=("crossover_age", "max"))
    summ.to_csv(os.path.join(sd, "crossover_summary.csv"))
    st.plot_time(runs, p, [0.1, 5, 15, 25], os.path.join(sd, "timeseries.png"), zoom=False)
    st.plot_time(runs, p, [0.1, 5, 15, 25], os.path.join(sd, "first_year.png"), zoom=True)

    with pd.option_context("display.width", 250):
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(pd.DataFrame(dom).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(b.to_string(float_format=lambda v: f"{v:.3f}"))
        print(summ.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
