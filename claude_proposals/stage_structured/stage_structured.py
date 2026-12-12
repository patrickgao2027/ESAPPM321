"""
[Claude proposal, written by Claude, not part of the user's own design]

The 4-ODE stage-structured competition model (juveniles J_i, adults A_i), species 1 = SA, 2 = PA:

    dJ1/dt = b1 A1 - m1 J1 - (dJ1 + a12 A2) J1        b  births by adults        m  maturation J -> A
    dA1/dt = m1 J1 - (dA1 + c1 A1) A1                  dJ, dA  baseline deaths   c  adult self-crowding
    dJ2/dt = b2 A2 - m2 J2 - (dJ2 + a21 A1) J2         a12  PA adults kill / block SA juveniles
    dA2/dt = m2 J2 - (dA2 + c2 A2) A2                  a21  SA adults kill / block PA juveniles

Self-limitation acts only on adults (c_i), competition between species acts only on the other species'
juveniles (a_ij). For bacteria in CF, "juvenile" can be read as newly arrived / planktonic / acute cells and
"adult" as established / biofilm / chronic cells (b = shedding from the biofilm, m = establishment).

Three parts:
  A. Theory. Species i alone settles at A_i* = (m_i b_i / (m_i + dJ_i) - dA_i) / c_i, J_i* = b_i A_i* / (m_i + dJ_i).
     Species i invades species j's equilibrium when R_i = b_i m_i / ((m_i + dJ_i + a_ij A_j*) dA_i) > 1.
     Both invade -> protected coexistence. Mapped over (a12, a21) against the unstructured LV rule
     (coexist only if each species limits itself more than the other: a12 < c1 and a21 < c2 in matching units).
  B. A simulated SA-first, PA-later infection showing the stage dynamics.
  C. Fit to the same co-infected trajectories as the poster model (full mode, the user's
     coinfected_trajectories), observing only S = J1 + A1 and P = J2 + A2. 12 rates plus the starting juvenile
     fraction; least squares, many starts. Compared with a constant-parameter LV fitted the same way, and with
     the poster's linear-K LV error (110.44). Identifiability: spread of parameters across near-best fits.

Outputs (claude_proposals/stage_structured/output/): invasion_map.png, example_infection.png, fit_starts.csv,
fit_summary.csv, fit_trajectories.png

Usage (from the CF_Math folder, about 5-15 minutes):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/stage_structured/stage_structured.py
"""

import argparse
import math
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from fit_utils import coinfected_trajectories, load_data  # noqa: E402

OUT = os.path.join(HERE, "output")   # kept apart from results/
DT = 0.01
STAGE_NAMES = ["b1", "m1", "dJ1", "dA1", "c1", "a12", "b2", "m2", "dJ2", "dA2", "c2", "a21", "f_juv"]
STAGE_BOUNDS = [(0.05, 20), (0.05, 20), (0.001, 10), (0.001, 10), (0.1, 20), (0, 50),
                (0.05, 20), (0.05, 20), (0.001, 10), (0.001, 10), (0.1, 20), (0, 50), (0.01, 0.99)]
LV_NAMES = ["r_s", "r_p", "K_s", "K_p", "a_sp", "a_ps"]
LV_BOUNDS = [(0.05, 20), (0.05, 20), (0.01, 1.5), (0.01, 1.5), (0, 5), (0, 5)]
LOG = {n for n in STAGE_NAMES + LV_NAMES if not n.startswith(("a1", "a2", "a_", "f_"))}
C = {"S": "#eb6834", "P": "#2a78d6"}
INK, INK2 = "#222222", "#777777"


# ---------------- model ----------------
def rhs(t, y, p):
    J1, A1, J2, A2 = np.maximum(y, 0)
    b1, m1, dJ1, dA1, c1, a12, b2, m2, dJ2, dA2, c2, a21 = p[:12]
    return [b1 * A1 - m1 * J1 - (dJ1 + a12 * A2) * J1, m1 * J1 - (dA1 + c1 * A1) * A1,
            b2 * A2 - m2 * J2 - (dJ2 + a21 * A1) * J2, m2 * J2 - (dA2 + c2 * A2) * A2]


def alone(b, m, dJ, dA, c):
    A = (m * b / (m + dJ) - dA) / c
    return (b * max(A, 0) / (m + dJ), max(A, 0))


def invasion_R(b, m, dJ, dA, a, A_other):
    return b * m / ((m + dJ + a * A_other) * dA)


@njit(cache=True)
def _f_stage(y, p):
    J1, A1, J2, A2 = max(y[0], 0.0), max(y[1], 0.0), max(y[2], 0.0), max(y[3], 0.0)
    out = np.empty(4)
    out[0] = p[0] * A1 - p[1] * J1 - (p[2] + p[5] * A2) * J1
    out[1] = p[1] * J1 - (p[3] + p[4] * A1) * A1
    out[2] = p[6] * A2 - p[7] * J2 - (p[8] + p[11] * A1) * J2
    out[3] = p[7] * J2 - (p[9] + p[10] * A2) * A2
    return out


@njit(cache=True)
def _f_lv(y, p):
    S, P = max(y[0], 0.0), max(y[1], 0.0)
    out = np.empty(2)
    out[0] = p[0] * S * (1 - (S + p[4] * P) / p[2])
    out[1] = p[1] * P * (1 - (P + p[5] * S) / p[3])
    return out


@njit(cache=True)
def sse_stage(p, t, S, P, starts):
    tot = 0.0
    for q in range(len(starts) - 1):
        a, b = starts[q], starts[q + 1]
        y = np.array([p[12] * S[a], (1 - p[12]) * S[a], p[12] * P[a], (1 - p[12]) * P[a]])
        for k in range(a + 1, b):
            gap = t[k] - t[k - 1]
            n = max(1, int(math.ceil(gap / DT)))
            h = gap / n
            for _ in range(n):
                k1 = _f_stage(y, p)
                k2 = _f_stage(y + 0.5 * h * k1, p)
                k3 = _f_stage(y + 0.5 * h * k2, p)
                k4 = _f_stage(y + h * k3, p)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                for i in range(4):
                    if not (y[i] > 0):
                        y[i] = 0.0
                    elif y[i] > 10:
                        return 1e10
            tot += (S[k] - y[0] - y[1]) ** 2 + (P[k] - y[2] - y[3]) ** 2
    return tot


@njit(cache=True)
def sse_lv(p, t, S, P, starts):
    tot = 0.0
    for q in range(len(starts) - 1):
        a, b = starts[q], starts[q + 1]
        y = np.array([S[a], P[a]])
        for k in range(a + 1, b):
            gap = t[k] - t[k - 1]
            n = max(1, int(math.ceil(gap / DT)))
            h = gap / n
            for _ in range(n):
                k1 = _f_lv(y, p)
                k2 = _f_lv(y + 0.5 * h * k1, p)
                k3 = _f_lv(y + 0.5 * h * k2, p)
                k4 = _f_lv(y + h * k3, p)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                for i in range(2):
                    if not (y[i] > 0):
                        y[i] = 0.0
                    elif y[i] > 10:
                        return 1e10
            tot += (S[k] - y[0]) ** 2 + (P[k] - y[1]) ** 2
    return tot


# ---------------- part A: invasion map ----------------
def invasion_map(path):
    base = dict(b=6.0, m=3.0, dJ=1.0, dA=0.5, c=8.0)                  # same life history for both species
    _, A_alone = alone(base["b"], base["m"], base["dJ"], base["dA"], base["c"])
    a_crit = (base["b"] * base["m"] / base["dA"] - base["m"] - base["dJ"]) / A_alone
    G = 2 * a_crit
    grid = np.linspace(0, G, 241)
    reg = np.zeros((len(grid), len(grid)))
    for i, a21 in enumerate(grid):
        for j, a12 in enumerate(grid):
            R1 = invasion_R(base["b"], base["m"], base["dJ"], base["dA"], a12, A_alone)   # SA into PA
            R2 = invasion_R(base["b"], base["m"], base["dJ"], base["dA"], a21, A_alone)   # PA into SA
            reg[i, j] = (R1 > 1) * 1 + (R2 > 1) * 2     # 3 coexist, 1 SA wins, 2 PA wins, 0 bistable
    fig, ax = plt.subplots(figsize=(7.2, 6), facecolor="white")
    cmap = matplotlib.colors.ListedColormap(["#8a5cc2", "#eb6834", "#2a78d6", "#9ad0b5"])
    ax.pcolormesh(grid, grid, reg, cmap=cmap, vmin=-0.5, vmax=3.5, shading="auto", alpha=0.75)
    ax.axvline(base["c"], color=INK, ls="--", lw=1.4)
    ax.axhline(base["c"], color=INK, ls="--", lw=1.4)
    ax.text(base["c"] + 1.5, 0.97 * G, "a12 = c (inter = intra)", fontsize=8, color=INK, rotation=90, va="top")
    ax.text(0.98 * G, base["c"] + 1.5, "a21 = c", fontsize=8, color=INK, ha="right")
    for lab, (x, y) in (("coexistence", (a_crit / 2, a_crit / 2)), ("SA wins", (a_crit / 2, 1.5 * a_crit)),
                        ("PA wins", (1.5 * a_crit, a_crit / 2)),
                        ("bistable\n(first one wins)", (1.5 * a_crit, 1.5 * a_crit))):
        ax.text(x, y, lab, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax.set_xlabel("a12: PA adults' effect on SA juveniles")
    ax.set_ylabel("a21: SA adults' effect on PA juveniles")
    ax.set_title("A. Invasion regimes of the stage-structured model\n(dashed: where unstructured LV would put "
                 "the coexistence boundary)", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return base, A_alone, a_crit


# ---------------- part B: example infection ----------------
def example(path):
    p = np.array([6, 3, 1, 0.5, 8, 15, 5, 4, 1, 0.4, 6, 5], float)
    sa = solve_ivp(rhs, (0, 4), [0.01, 0.0, 0, 0], args=(p,), dense_output=True, max_step=0.01)
    y0 = sa.y[:, -1] + np.array([0, 0, 0.005, 0])
    sb = solve_ivp(rhs, (4, 14), y0, args=(p,), dense_output=True, max_step=0.01)
    t = np.r_[sa.t, sb.t]
    y = np.c_[sa.y, sb.y]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), facecolor="white")
    ax[0].plot(t, y[0], color=C["S"], ls="--", lw=1.8, label="SA juveniles / newcomers (J1)")
    ax[0].plot(t, y[1], color=C["S"], lw=2.4, label="SA adults / established (A1)")
    ax[0].plot(t, y[2], color=C["P"], ls="--", lw=1.8, label="PA juveniles / newcomers (J2)")
    ax[0].plot(t, y[3], color=C["P"], lw=2.4, label="PA adults / established (A2)")
    ax[1].plot(t, y[0] + y[1], color=C["S"], lw=2.4, label="SA total (what 16S sees)")
    ax[1].plot(t, y[2] + y[3], color=C["P"], lw=2.4, label="PA total (what 16S sees)")
    for a in ax:
        a.axvline(4, color=INK2, ls=":", lw=1)
        a.set_xlabel("Time (years, illustrative)")
        a.set_ylabel("Abundance (illustrative)")
        a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_title("B. SA first, PA arrives at t = 4: the four stages", loc="left", fontsize=10, fontweight="bold")
    ax[1].set_title("C. The same run seen as totals only", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return p


# ---------------- part C: fit ----------------
def to_z(x, names, bounds):
    return np.array([math.log(v) if n in LOG else v for v, n in zip(x, names)])


def from_z(z, names):
    return np.array([math.exp(v) if n in LOG else v for v, n in zip(z, names)])


def zbounds(names, bounds):
    return [(math.log(lo), math.log(hi)) if n in LOG else (lo, hi) for (lo, hi), n in zip(bounds, names)]


def fit_one(kind, data, s, seed):
    names, bounds, fun = (STAGE_NAMES, STAGE_BOUNDS, sse_stage) if kind == "stage" else (LV_NAMES, LV_BOUNDS, sse_lv)
    zb = zbounds(names, bounds)
    rng = np.random.default_rng([seed, s])
    if True:
        z0 = np.array([rng.uniform(lo, hi) for lo, hi in zb])
        if kind == "lv":
            z0[2:4] = np.log(rng.uniform(0.1, 0.8, 2))
            z0[4:6] = rng.uniform(0, 1.2, 2)
        else:
            z0[[5, 11]] = rng.uniform(0, 10, 2)

        def obj(z):
            v = fun(from_z(z, names), *data)
            return v if np.isfinite(v) else 1e10

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(obj, z0, method="L-BFGS-B", bounds=zb, options={"maxiter": 200})
            res = minimize(obj, res.x, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6})
            res.x = np.clip(res.x, [b[0] for b in zb], [b[1] for b in zb])
        x = from_z(res.x, names)
        return {"model": kind, "start": s, "SSE": obj(res.x), **dict(zip(names, x))}


def fit_many(kind, data, n_starts, seed, workers):
    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fit_one, kind, data, s, seed) for s in range(n_starts)]
        for fu in futs:
            rows.append(fu.result())
            print(f"  {kind} start {rows[-1]['start']:2d}: SSE {rows[-1]['SSE']:.3f}", flush=True)
    return pd.DataFrame(rows)


def stage_equilibrium(x):
    p = x[:12]
    y0 = [0.05, 0.05, 0.05, 0.05]
    sol = solve_ivp(rhs, (0, 300), y0, args=(p,), method="LSODA", rtol=1e-8, atol=1e-10)
    J1, A1, J2, A2 = sol.y[:, -1]
    return J1 + A1, J2 + A2


def lv_equilibrium(x):
    r_s, r_p, K_s, K_p, a_sp, a_ps = x
    den = 1 - a_sp * a_ps
    return (K_s - a_sp * K_p) / den, (K_p - a_ps * K_s) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=24)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)

    base, A_alone, a_crit = invasion_map(os.path.join(OUT, "invasion_map.png"))
    print(f"A. life history {base}: species alone A* = {A_alone:.4f}; each species invades the other while "
          f"a < {a_crit:.2f} (unstructured LV boundary would be a = c = {base['c']})", flush=True)
    example(os.path.join(OUT, "example_infection.png"))

    trajs = coinfected_trajectories(load_data(), "full", 3)
    t = np.concatenate([tr[0] for tr in trajs]).astype(float)
    S = np.concatenate([tr[1] for tr in trajs]).astype(float)
    P = np.concatenate([tr[2] for tr in trajs]).astype(float)
    starts = np.r_[0, np.cumsum([len(tr[0]) for tr in trajs])].astype(np.int64)
    data = (t, S, P, starts)
    print(f"C. {len(trajs)} co-infected trajectories, {len(t)} samples ({len(t) - len(trajs)} scored)", flush=True)

    res = pd.concat([fit_many("lv", data, max(8, args.starts // 2), 1, args.workers),
                     fit_many("stage", data, args.starts, 2, args.workers)])
    res.to_csv(os.path.join(OUT, "fit_starts.csv"), index=False)

    summ = []
    for kind, names in (("lv", LV_NAMES), ("stage", STAGE_NAMES)):
        r = res[res.model == kind].sort_values("SSE")
        best = r.iloc[0]
        near = r[r.SSE <= best.SSE * 1.02]
        eq = (stage_equilibrium(best[names].to_numpy(float)) if kind == "stage"
              else lv_equilibrium(best[names].to_numpy(float)))
        row = {"model": "stage-structured (12 rates + start split)" if kind == "stage" else "LV, constant parameters",
               "free parameters": len(names), "best SSE": best.SSE, "starts within 2% of best": len(near),
               "n starts": len(r), "S* / P* at best": f"{eq[0]:.3f} / {eq[1]:.3f}"}
        for n in names:
            v = near[n].to_numpy(float)
            row[f"{n} best"] = best[n]
            row[f"{n} range (near-best)"] = f"{v.min():.3g} - {v.max():.3g}"
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(OUT, "fit_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 40):
        print(summ.T.to_string())
    print("poster model (linear K, r fixed, 2 fitted alphas) SSE on the same samples: 110.44")

    # a few patients: data vs best stage and LV fits
    bs = res[res.model == "stage"].sort_values("SSE").iloc[0][STAGE_NAMES].to_numpy(float)
    bl = res[res.model == "lv"].sort_values("SSE").iloc[0][LV_NAMES].to_numpy(float)
    order = np.argsort([-len(tr[0]) for tr in trajs])[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), facecolor="white")
    for ax, i in zip(axes.flat, order):
        tt, SS, PP = trajs[i]
        tf = np.linspace(tt.min(), tt.max(), 400)
        f = bs[12]
        ys = solve_ivp(rhs, (tf[0], tf[-1]), [f * SS[0], (1 - f) * SS[0], f * PP[0], (1 - f) * PP[0]], args=(bs,),
                       t_eval=tf, method="LSODA").y
        yl = solve_ivp(lambda _t, y: [bl[0] * max(y[0], 0) * (1 - (y[0] + bl[4] * y[1]) / bl[2]),
                                      bl[1] * max(y[1], 0) * (1 - (y[1] + bl[5] * y[0]) / bl[3])],
                       (tf[0], tf[-1]), [SS[0], PP[0]], t_eval=tf, method="LSODA").y
        ax.plot(tt, SS, "o", color=C["S"], ms=5, label="SA data")
        ax.plot(tt, PP, "s", color=C["P"], ms=5, label="PA data")
        ax.plot(tf, ys[0] + ys[1], color=C["S"], lw=2, label="stage model SA")
        ax.plot(tf, ys[2] + ys[3], color=C["P"], lw=2, label="stage model PA")
        ax.plot(tf, yl[0], color=C["S"], lw=1.2, ls=":", label="LV SA")
        ax.plot(tf, yl[1], color=C["P"], lw=1.2, ls=":", label="LV PA")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Age (years)")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Co-infected patients with the most visits: best stage-structured fit (solid) vs constant LV (dotted)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fit_trajectories.png"), dpi=140, facecolor="white")
    plt.close(fig)
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
