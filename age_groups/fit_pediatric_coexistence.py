"""
Pediatric (< 18) alpha fits forced to an INTERIOR stable coexistence point.

Competitive LV coexistence point:
    S* = (K_s - a_sp K_p) / (1 - a_sp a_ps),   P* = (K_p - a_ps K_s) / (1 - a_sp a_ps)
Positive AND stable (stable node) exactly when
    a_ps < K_p / K_s < 1 / a_sp          (equivalently a_sp K_p < K_s and a_ps K_s < K_p;
                                          a_sp a_ps < 1 then follows)
The reversed ordering 1/a_sp < K_p/K_s < a_ps also gives S*, P* > 0 but a_sp a_ps > 1, which is
a SADDLE (unstable, bistable: one species wins depending on the start), so it is not used.

Earlier pediatric fits sat on the edge of this region (S* ~ 0). Here the edge is pushed inwards:
    S* >= delta and P* >= delta   (delta = 0 reproduces the old fit; delta = 0.01 is the
                                   presence threshold used to define PA / SA state in the data)
With a_sp a_ps < 1 these imply the strict stable-coexistence inequalities above.

K_s > K_p for children is checked, not imposed: K comes from separate data (single-species peaks).

Two pediatric setups (both use the current data table, so CF_DATA / CF_RESULTS apply):
    A  constant K   K = median pediatric single-species peak; r shared with adults
                    (as age_groups/fit_by_age_group.py --r-mode shared)
    B  linear K     K(age) linear (results/.../carrying_capacity/K_by_age.json), r refitted
                    (as age_groups/fit_linear_K_age.py); S*, P* >= delta at every pediatric age
                    (S*(age), P*(age) are linear in age for fixed alphas, so the two end ages suffice)

Outputs (<results>/age_groups/pediatric_coexistence/): params.csv, params.json

Usage (from the CF_Math folder):
    python age_groups/fit_pediatric_coexistence.py
    python age_groups/fit_pediatric_coexistence.py --deltas 0 0.01 0.05
"""

import argparse
import json
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
for sub in ("model", "growth_rates", "alphas", "age_groups"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import fit_by_age_group as fag  # noqa: E402
import fit_linear_K_age as flk  # noqa: E402
from baseline_model import calculate_stability  # noqa: E402
from fit_utils import RESULTS, coinfected_trajectories, load_data, write_json  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "age_groups", "pediatric_coexistence")
EPS = 1e-6
MODES = ("coinfected", "full")


def starts(n, ok, seed):
    rng = np.random.default_rng(seed)
    out = []
    tries = 0
    while len(out) < n and tries < 200000:
        x = [rng.uniform(0, 6), rng.uniform(0, 2)]
        tries += 1
        if ok(x):
            out.append(x)
    return out


def solve(obj, cons, ok, n_starts, seed):
    best = None
    for x0 in starts(n_starts, ok, seed):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(obj, x0, method="SLSQP", bounds=[(0, 20), (0, 20)], constraints=cons,
                           options={"maxiter": 200})
        key = (not ok(res.x, tol=1e-6), res.fun)
        if best is None or key < best[0]:
            best = (key, res)
    return best[1].x, not best[0][0]


def eq_const(x, Ks, Kp):
    den = 1 - x[0] * x[1]
    return (Ks - x[0] * Kp) / den, (Kp - x[1] * Ks) / den


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.01, 0.05])
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    t0 = time.time()

    df = load_data()
    ped, adu = df[df.age_years < 18], df[df.age_years >= 18]
    rows = []

    # ---------- A: constant pediatric K, shared r ----------
    Ks_all = {"pediatric": fag.fit_K(ped), "adult": fag.fit_K(adu)}
    r = fag.fit_r_shared({"pediatric": ped, "adult": adu}, Ks_all)
    Ks, Kp = Ks_all["pediatric"]["K_s"], Ks_all["pediatric"]["K_p"]
    print(f"A: pediatric K_s = {Ks:.3f}, K_p = {Kp:.3f}  (K_s > K_p: {Ks > Kp});  r_s = {r['r_s']:.3f}, r_p = {r['r_p']:.3f}")
    fixed = (r["r_s"], r["r_p"], Ks, Kp)
    for mode in MODES:
        trajs = coinfected_trajectories(ped, mode, fag.MIN_SAMPLES)
        for d in args.deltas:
            def ok(x, tol=0.0, d=d):
                s, pp = eq_const(x, Ks, Kp)
                return x[0] * x[1] < 1 and s >= d - tol and pp >= d - tol
            cons = [{"type": "ineq", "fun": lambda x: (1 - EPS) - x[0] * x[1]},
                    {"type": "ineq", "fun": lambda x, d=d: (Ks - x[0] * Kp) - d * (1 - x[0] * x[1])},
                    {"type": "ineq", "fun": lambda x, d=d: (Kp - x[1] * Ks) - d * (1 - x[0] * x[1])}]
            x, feas = solve(lambda a: fag.alpha_loss(a, fixed, trajs), cons, ok, args.starts, args.seed)
            s, pp = eq_const(x, Ks, Kp)
            theta = (*fixed, x[0], x[1])
            eig, verdict = calculate_stability(s, pp, *theta)
            parts = fag.sse_parts(theta, trajs, *fag.scored_means(trajs))
            eqp = fag.sse_parts(theta, trajs, s, pp)
            rows.append({"setup": "A constant K", "mode": mode, "delta": d, "K_s": Ks, "K_p": Kp,
                         "r_s": r["r_s"], "r_p": r["r_p"], "alpha_sp": x[0], "alpha_ps": x[1],
                         "alpha_ps < Kp/Ks": x[1] < Kp / Ks, "Kp/Ks": Kp / Ks, "1/alpha_sp": 1 / x[0] if x[0] > 0 else np.inf,
                         "Kp/Ks < 1/alpha_sp": x[0] * Kp / Ks < 1, "feasible": feas,
                         "S*": s, "P*": pp, "eig1": float(np.real(eig).max()), "eig2": float(np.real(eig).min()),
                         "stability": verdict, "n_patients": len(trajs), "n_scored": parts["n"],
                         **fag.r2_from(parts),
                         "R2_vs_eq": 1 - (parts["sse_S"] + parts["sse_P"]) / (eqp["sst_S"] + eqp["sst_P"]),
                         "sse": parts["sse_S"] + parts["sse_P"]})
            print(f"  A {mode} delta={d}: a_sp={x[0]:.3f} a_ps={x[1]:.3f} S*={s:.3f} P*={pp:.3f} {verdict} "
                  f"R2={rows[-1]['R2']:.3f} ({time.time() - t0:.0f}s)")

    # ---------- B: linear K(age), option 2's r ----------
    # r is option 2's: fitted with the alphas on the co-infected trajectories (full mode) by
    # age_groups/refit_r_coinfected.py, stored in age_groups/linear_K/params.json.
    K = flk.Kage()
    lj = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    rB = (float(lj["r_s"]), float(lj["r_p"]))
    print(f"B: r_s = {rB[0]:.3f}, r_p = {rB[1]:.3f} ({lj.get('r_source', 'stretches')})")
    for mode in MODES:
        trajs = coinfected_trajectories(ped, mode, 3)
        ages = np.concatenate([t for t, _S, _P in trajs])
        a_lo, a_hi = float(ages.min()), float(ages.max())
        ends = np.array([a_lo, a_hi])
        kse, kpe = K.Ks(ends), K.Kp(ends)
        print(f"B {mode}: ages {a_lo:.2f}-{a_hi:.2f}, K_s {kse.round(3)}, K_p {kpe.round(3)} (K_s > K_p: {bool(np.all(kse > kpe))})")
        for d in args.deltas:
            def ok(x, tol=0.0, d=d):
                if x[0] * x[1] >= 1:
                    return False
                s, pp = flk.equilibrium(ends, x[0], x[1], K)
                return bool(np.all(s >= d - tol) and np.all(pp >= d - tol))
            cons = [{"type": "ineq", "fun": lambda x: (1 - EPS) - x[0] * x[1]}]
            for i in range(2):
                cons.append({"type": "ineq", "fun": lambda x, i=i, d=d: (kse[i] - x[0] * kpe[i]) - d * (1 - x[0] * x[1])})
                cons.append({"type": "ineq", "fun": lambda x, i=i, d=d: (kpe[i] - x[1] * kse[i]) - d * (1 - x[0] * x[1])})
            x, feas = solve(lambda a: flk.loss(a, rB, K, trajs), cons, ok, args.starts, args.seed)
            sc = flk.r2([flk.scores(trajs, rB, x, K)])
            s, pp = flk.equilibrium(ends, x[0], x[1], K)
            verd = []
            for i, a in enumerate(ends):
                eig, v = calculate_stability(s[i], pp[i], rB[0], rB[1], kse[i], kpe[i], x[0], x[1])
                verd.append(v)
            rows.append({"setup": "B linear K", "mode": mode, "delta": d,
                         "K_s": f"{kse[0]:.3f}->{kse[1]:.3f}", "K_p": f"{kpe[0]:.3f}->{kpe[1]:.3f}",
                         "r_s": rB[0], "r_p": rB[1], "alpha_sp": x[0], "alpha_ps": x[1],
                         "alpha_ps < Kp/Ks": bool(np.all(x[1] < kpe / kse)), "Kp/Ks": f"{kpe[0] / kse[0]:.3f}->{kpe[1] / kse[1]:.3f}",
                         "1/alpha_sp": 1 / x[0] if x[0] > 0 else np.inf, "Kp/Ks < 1/alpha_sp": bool(np.all(x[0] * kpe / kse < 1)),
                         "feasible": feas, "S*": f"{s[0]:.3f}->{s[1]:.3f}", "P*": f"{pp[0]:.3f}->{pp[1]:.3f}",
                         "stability": "/".join(sorted(set(verd))), "n_patients": len(trajs),
                         **{k: sc[k] for k in ("n_scored", "R2", "R2_S", "R2_P", "R2_vs_eq", "sse")}})
            print(f"  B {mode} delta={d}: a_sp={x[0]:.3f} a_ps={x[1]:.3f} S* {s.round(3)} P* {pp.round(3)} "
                  f"R2={sc['R2']:.3f} ({time.time() - t0:.0f}s)")

    tab = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    tab.to_csv(os.path.join(OUT_DIR, "params.csv"), index=False)
    write_json(os.path.join(OUT_DIR, "params.json"),
               [{k: (v if not isinstance(v, (np.floating, np.bool_)) else v.item()) for k, v in r_.items()}
                for r_ in rows])
    print(f"Saved to {OUT_DIR}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
