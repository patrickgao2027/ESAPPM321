"""
Simulate the fitted model forward from a grid of initial conditions (12 x 12 grid with S0 + P0 <= 1,
so 78 runs per start age, not patients) to age 55. Reports the crossover age where P overtakes S
and stays ahead, and the time to reach equilibrium.
Output: <RESULTS>/simulations/option<N>_<mode>/

The report's simulation (Section 4.3):
    CF_RESULTS=results/dupavg python analysis/simulate_trajectories.py --option 2 --r-source coinfected
Other usage:
    CF_RESULTS=results/dupavg python analysis/simulate_trajectories.py --option 1 --mode coinfected
    CF_RESULTS=results/dupavg python analysis/simulate_trajectories.py --option 2 --start-ages 0.1 10 30
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

from fit_utils import RESULTS  # noqa: E402

END_AGE = 55.0      # every run is integrated to this age (about the oldest age in the data)
K_FLOOR = 1e-3      # lower limit on K, as in fit_linear_K_age.py
C = {"S": "#eb6834", "P": "#2a78d6"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"


# ---------------- Parameters ----------------
def load_params(option, mode, r_source="stretches"):
    """Return a dict with r_s, r_p and functions Ks(age), Kp(age), alphas(age) -> (a_sp, a_ps).
    r_source="coinfected" (option 2 only): r and alphas from age_groups/refit_r_coinfected.py."""
    if option == 1:
        c = pd.read_csv(os.path.join(RESULTS, "age_groups", "r_shared", "params.csv"))
        o = c[(c.group == "all") & (c["mode"] == mode)].iloc[0]
        return {"r_s": o.r_s, "r_p": o.r_p,
                "Ks": lambda a: o.K_s + 0 * np.asarray(a, float),
                "Kp": lambda a: o.K_p + 0 * np.asarray(a, float),
                "alphas": lambda a: (o.alpha_sp, o.alpha_ps),
                "label": f"Option 1: constant K (K_s={o.K_s:.3f}, K_p={o.K_p:.3f}), "
                         f"a_sp={o.alpha_sp:.3f}, a_ps={o.alpha_ps:.3f}"}
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    (s0, s1), (p0, p1) = j["K_linear"]["K_s"], j["K_linear"]["K_p"]
    Ks = lambda a: np.maximum(s0 + s1 * np.asarray(a, float), K_FLOOR)
    Kp = lambda a: np.maximum(p0 + p1 * np.asarray(a, float), K_FLOOR)
    if option == 2 and r_source == "coinfected":
        q = json.load(open(os.path.join(RESULTS, "r_refit_coinfected", "params.json")))[mode]
        return {"r_s": q["r_s"], "r_p": q["r_p"], "Ks": Ks, "Kp": Kp,
                "alphas": lambda a: (q["alpha_sp"], q["alpha_ps"]),
                "label": f"Option 2 (r fitted on co-infected trajectories): r_s={q['r_s']:.2f}, r_p={q['r_p']:.2f}, "
                         f"K_s={s0:.3f}{s1:+.4f}·age, K_p={p0:.3f}{p1:+.4f}·age, "
                         f"a_sp={q['alpha_sp']:.3f}, a_ps={q['alpha_ps']:.3f}"}
    if option == 2:
        al = j["alphas"][f"constant_all_{mode}"]
        alphas = lambda a: (al["alpha_sp"], al["alpha_ps"])
        lab = f"a_sp={al['alpha_sp']:.3f}, a_ps={al['alpha_ps']:.3f}"
    else:
        ped, adu = j["alphas"][f"split_pediatric_{mode}"], j["alphas"][f"split_adult_{mode}"]
        alphas = lambda a: ((ped["alpha_sp"], ped["alpha_ps"]) if a < 18 else (adu["alpha_sp"], adu["alpha_ps"]))
        lab = (f"pediatric a_sp={ped['alpha_sp']:.3f}, a_ps={ped['alpha_ps']:.3f}; "
               f"adult a_sp={adu['alpha_sp']:.3f}, a_ps={adu['alpha_ps']:.3f}")
    return {"r_s": j["r_s"], "r_p": j["r_p"], "Ks": Ks, "Kp": Kp, "alphas": alphas,
            "label": f"Option {option}: K_s={s0:.3f}{s1:+.4f}·age, K_p={p0:.3f}{p1:+.4f}·age, {lab}"}


# ---------------- Model ----------------
def rhs(age, y, p):
    """Right-hand side of the age-dependent LV model; K and alpha are looked up at the current age."""
    S, P = max(y[0], 0.0), max(y[1], 0.0)
    a_sp, a_ps = p["alphas"](age)
    ks, kp = float(p["Ks"](age)), float(p["Kp"](age))
    return [p["r_s"] * S * (1 - (S + a_sp * P) / ks),
            p["r_p"] * P * (1 - (P + a_ps * S) / kp)]


def equilibrium(ages, p):
    """Coexistence point at each age, clipped at 0 where it leaves the positive quadrant."""
    out = []
    for a in ages:
        a_sp, a_ps = p["alphas"](a)
        ks, kp = float(p["Ks"](a)), float(p["Kp"](a))
        den = 1 - a_sp * a_ps
        out.append((max((ks - a_sp * kp) / den, 0), max((kp - a_ps * ks) / den, 0)))
    return np.array(out)


def equilibrium_crossover(p):
    """
    Ages where the equilibrium switches from SA-dominant to PA-dominant (P* - S* changes from
    <= 0 to > 0), found on a fine grid (0.001-year steps) up to END_AGE.
    """
    ages = np.linspace(0.01, END_AGE, 55001)
    eq = equilibrium(ages, p)
    d = eq[:, 1] - eq[:, 0]
    idx = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
    return [float(ages[i + 1]) for i in idx]


def run_crossover(t, y):
    """Age where P overtakes S for the last time (P > S from then to the end); NaN if never."""
    d = y[1] - y[0]
    if d[-1] <= 0:
        return np.nan, "SA-dominant at end"
    up = np.where((d[:-1] <= 0) & (d[1:] > 0))[0]
    if len(up) == 0:
        return np.nan, "PA-dominant throughout"
    return float(t[up[-1] + 1]), "crossed"


def simulate(p, start_age, S0, P0):
    """Integrate one run from (S0, P0) at start_age to END_AGE with LSODA; returns (ages, [S, P])."""
    # dense output: fine steps in the first year (fast transient), coarser afterwards
    t_eval = np.unique(np.r_[start_age + np.geomspace(1e-3, 1, 300) - 1e-3,
                             np.arange(start_age + 1, END_AGE, 0.01), END_AGE])
    t_eval = np.clip(t_eval, start_age, END_AGE)
    t_eval = np.unique(t_eval)
    sol = solve_ivp(rhs, (start_age, END_AGE), [S0, P0], t_eval=t_eval, args=(p,),
                    method="LSODA", rtol=1e-6, atol=1e-9)
    return sol.t, sol.y


# ---------------- Plots ----------------
def style(ax):
    """Shared plot styling (background, grid, no top/right axis lines)."""
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


SETTLE_TOL = 0.05   # a run counts as "at equilibrium" once S and P both stay within 0.05 of S*, P*


def settle_age(r, p):
    """First age after which both S and P stay within SETTLE_TOL of the moving equilibrium."""
    eq = equilibrium(r["t"], p)
    off = (np.abs(r["y"][0] - eq[:, 0]) > SETTLE_TOL) | (np.abs(r["y"][1] - eq[:, 1]) > SETTLE_TOL)
    if not off.any():
        return float(r["t"][0])
    last = int(np.where(off)[0][-1])
    return float(r["t"][min(last + 1, len(r["t"]) - 1)])


def settling_table(runs, p):
    """For each start age: median, 90th percentile and max years until the runs settle (settle_age)."""
    rows = []
    for a0 in sorted({r["start_age"] for r in runs}):
        yrs = np.array([settle_age(r, p) - a0 for r in runs if r["start_age"] == a0])
        rows.append({"start_age": a0, "runs": len(yrs), "years_to_settle_median": np.median(yrs),
                     "years_to_settle_p90": np.quantile(yrs, 0.9), "years_to_settle_max": yrs.max()})
    return pd.DataFrame(rows)


def plot_time(runs, p, start_ages, path, zoom, settle=None):
    """
    Figure: S(age) and P(age) for every run, one panel per start age, with the equilibrium path
    S*(age), P*(age) dashed and the S* = P* age marked. zoom=True shows only the first year
    after the start; `settle` (from settling_table) adds the median settling time.
    """
    n = len(start_ages)
    ncol = 2 if n == 4 else n
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.4 * nrow + 0.6), facecolor=SURF,
                             sharey=True, squeeze=False)
    for ax, a0 in zip(axes.flat, start_ages):
        style(ax)
        for r in runs:
            if r["start_age"] != a0:
                continue
            ax.plot(r["t"], r["y"][0], color=C["S"], lw=0.7, alpha=0.25)
            ax.plot(r["t"], r["y"][1], color=C["P"], lw=0.7, alpha=0.25)
        hi = a0 + 1 if zoom else END_AGE
        ages = np.linspace(a0, hi, 300)
        eq = equilibrium(ages, p)
        ax.plot(ages, eq[:, 0], color=C["S"], lw=2.6, ls="--", label="S* (equilibrium)")
        ax.plot(ages, eq[:, 1], color=C["P"], lw=2.6, ls="--", label="P* (equilibrium)")
        for xc in equilibrium_crossover(p):
            if a0 <= xc <= hi:
                ax.axvline(xc, color="#111", lw=1, ls=":")
                if not zoom:
                    ax.text(xc + 0.6, 0.66, f"S* = P*\n{xc:.1f} y", fontsize=8, va="top", color="#111")
        if settle is not None and not zoom:
            row = settle[settle.start_age == a0]
            if len(row):
                med, p90 = float(row.years_to_settle_median.iloc[0]), float(row.years_to_settle_p90.iloc[0])
                ax.axvspan(a0, a0 + med, color="#8a5cd1", alpha=0.10)
                ax.axvline(a0 + med, color="#8a5cd1", lw=1.4)
                ax.text(a0 + med + 0.6, 0.97, f"at equilibrium\nafter {med:.1f} y\n(90% of runs\nby {p90:.1f} y)",
                        fontsize=8, va="top", color="#5b3a99", bbox=dict(facecolor=SURF, edgecolor="none", pad=1.5))
        ax.set_xlim(a0, hi)
        ax.set_ylim(0, 1)
        ax.set_title(f"Start at age {a0:g}", loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("Age (years)", color=INK2)
    for row in axes:
        row[0].set_ylabel("Relative abundance", color=INK2)
    axes[0, 0].plot([], [], color=C["S"], label="S runs")
    axes[0, 0].plot([], [], color=C["P"], label="P runs")
    if settle is not None and not zoom:
        axes[0, 0].plot([], [], color="#8a5cd1", lw=6, alpha=0.25,
                        label=f"time to reach equilibrium (both within {SETTLE_TOL})")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=len(l))
    import re
    params = re.sub(r"^Option \d[^:]*:\s*", "", p["label"])
    n_runs = sum(1 for r in runs if r["start_age"] == start_ages[0])
    title = (f"Simulated trajectories from {n_runs} starting points per start age settle onto the age-dependent "
             f"equilibrium" + ("  (first year after start)" if zoom else "") + "\n" + params)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10,
                 color="#111111")
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)


def plot_phase(runs, p, path):
    """Figure: every run in the (P, S) plane coloured by age, with the moving equilibrium path."""
    fig, ax = plt.subplots(figsize=(7, 6.4), facecolor=SURF)
    style(ax)
    norm = plt.Normalize(0, END_AGE)
    for r in runs:
        ax.scatter(r["y"][1][::5], r["y"][0][::5], c=r["t"][::5], cmap="viridis", norm=norm, s=1.5, alpha=0.35)
        ax.plot(r["y"][1][0], r["y"][0][0], "o", ms=2.5, mfc="none", mec=INK2, alpha=0.5)
    ages = np.linspace(0.05, END_AGE, 400)
    eq = equilibrium(ages, p)
    ax.plot(eq[:, 1], eq[:, 0], color="#111", lw=2.2, label="equilibrium path (age 0 → 55)")
    ax.annotate("age 0", (eq[0, 1], eq[0, 0]), xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.annotate(f"age {END_AGE:g}", (eq[-1, 1], eq[-1, 0]), xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.plot([0, 1], [1, 0], color=GRID, lw=1, ls=":")          # S + P = 1
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    fig.colorbar(sm, ax=ax, label="Age (years)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("P (Pseudomonas)", color=INK2)
    ax.set_ylabel("S (Staphylococcus)", color=INK2)
    ax.set_title("Trajectories in the S–P plane (open circles = starting points)", loc="left",
                 fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.text(0.01, 0.005, p["label"], fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURF)
    plt.close(fig)


def main():
    """Load parameters, run the grid of simulations, then save settling times, crossovers and figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--option", type=int, choices=[1, 2, 3], default=2)
    ap.add_argument("--mode", choices=["full", "coinfected"], default="full")
    ap.add_argument("--r-source", choices=["stretches", "coinfected"], default="stretches",
                    help="option 2: r from single-species stretches (original) or refitted on co-infected trajectories")
    ap.add_argument("--start-ages", type=float, nargs="+", default=[0.1, 1, 2, 5, 10, 15, 20, 25, 30])
    ap.add_argument("--n-grid", type=int, default=12,
                    help="grid points per axis for S0 and P0 between 0.01 and 0.95 (pairs with S0 + P0 <= 1)")
    ap.add_argument("--plot-ages", type=float, nargs="+", default=[0.1, 5, 15, 25],
                    help="start ages shown in the time-series panels")
    args = ap.parse_args()

    p = load_params(args.option, args.mode, args.r_source)
    print(p["label"])
    runs, rows = [], []
    # Every start age gets the same grid of starting abundances (only pairs with S0 + P0 <= 1,
    # since relative abundances can't add up to more than 1).
    grid = np.linspace(0.01, 0.95, args.n_grid)
    for a0 in args.start_ages:
        for S0 in grid:
            for P0 in grid:
                if S0 + P0 > 1:
                    continue
                t, y = simulate(p, a0, S0, P0)
                rid = len(runs)
                runs.append({"start_age": a0, "S0": S0, "P0": P0, "t": t, "y": y})
                rows.append(pd.DataFrame({"run": rid, "start_age": a0, "S0": S0, "P0": P0,
                                          "age": t, "S": y[0], "P": y[1]}))
    out = os.path.join(RESULTS, "simulations", f"option{args.option}_{args.mode}"
                       + ("_rrefit" if args.r_source == "coinfected" else ""))
    os.makedirs(out, exist_ok=True)
    pd.concat(rows).to_csv(os.path.join(out, "trajectories.csv"), index=False)
    shown = [a for a in args.plot_ages if a in args.start_ages]
    settle = settling_table(runs, p)
    settle.to_csv(os.path.join(out, "settling.csv"), index=False)
    print(f"Years to get within {SETTLE_TOL} of the equilibrium (S and P) and stay there:")
    print(settle.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    plot_time(runs, p, shown, os.path.join(out, "timeseries.png"), zoom=False, settle=settle)
    plot_time(runs, p, shown, os.path.join(out, "first_year.png"), zoom=True)
    plot_phase(runs, p, os.path.join(out, "phase_plane.png"))

    # ---- crossovers: when (if ever) each run becomes PA-dominant for good ----
    cx = []
    for i, r in enumerate(runs):
        age, kind = run_crossover(r["t"], r["y"])
        cx.append({"run": i, "start_age": r["start_age"], "S0": r["S0"], "P0": r["P0"], "crossover_age": age,
                   "outcome": kind, "S_end": r["y"][0][-1], "P_end": r["y"][1][-1]})
    cx = pd.DataFrame(cx)
    cx.to_csv(os.path.join(out, "crossovers.csv"), index=False)
    eqx = equilibrium_crossover(p)
    summ = cx.groupby("start_age").agg(runs=("run", "size"),
                                       crossed=("outcome", lambda v: int((v == "crossed").sum())),
                                       PA_throughout=("outcome", lambda v: int((v == "PA-dominant throughout").sum())),
                                       SA_at_end=("outcome", lambda v: int((v == "SA-dominant at end").sum())),
                                       crossover_median=("crossover_age", "median"),
                                       crossover_min=("crossover_age", "min"),
                                       crossover_max=("crossover_age", "max"))
    summ.to_csv(os.path.join(out, "crossover_summary.csv"))
    print(f"equilibrium crossover (S* = P*): {', '.join(f'{x:.2f}' for x in eqx) or 'none'}")
    print(summ.to_string(float_format=lambda x: f"{x:.2f}"))
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURF)
    style(ax)
    v = cx.crossover_age.dropna()
    if len(v):
        ax.hist(v, bins=np.arange(0, END_AGE + 0.25, 0.25), color=C["P"], alpha=0.8)
    for xc in eqx:
        ax.axvline(xc, color="#111", ls="--", lw=1.5, label=f"S* = P* at {xc:.1f} y")
    ax.set_xlabel("Age at which P overtakes S for good (years)", color=INK2)
    ax.set_ylabel("Runs", color=INK2)
    ax.set_title(f"Crossover ages over {len(cx)} runs ({int(v.size)} crossed; "
                 f"{int((cx.outcome == 'PA-dominant throughout').sum())} PA-dominant from the start; "
                 f"{int((cx.outcome == 'SA-dominant at end').sum())} SA at 55)", loc="left", fontsize=9.5,
                 fontweight="bold")
    if eqx:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "crossover_hist.png"), dpi=130, facecolor=SURF)
    plt.close(fig)
    print(f"{len(runs)} runs saved to {out}")


if __name__ == "__main__":
    main()
