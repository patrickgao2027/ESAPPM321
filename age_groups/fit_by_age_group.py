"""
Staged fit (K -> r -> alpha) separately for each age group, with R^2, 5-fold patient
cross-validation and a patient bootstrap.

Groups (by sample age):  all = every age (constant-parameter reference)
                         pediatric = age < 18
                         adult     = age >= 18
A patient followed across age 18 contributes to both groups (their samples are split at 18).

Per group, same methods as the constant-parameter staged pipeline:
    K      median of each patient's peak in single-species samples   (carrying_capacity/find_K.py)
    r      one logistic r per species on single-species stretches     (growth_rates/fit_growth_rates.py)
    alpha  SLSQP multi-start, r and K fixed, coexistence constraints  (alphas/fit_alphas_staged.py)
           modes: coinfected (only "both" samples) and full (everything after first co-infection)

Scores (alpha step, scored samples = every sample after a trajectory's first, which is the start):
    R2         = 1 - SSE(LV) / SSE(predict the mean S and mean P)    "better than guessing the average?"
    R2_S, R2_P = the same for each species separately
    R2_vs_eq   = 1 - SSE(LV) / SSE(predict S*, P* for every sample)  "do the dynamics add anything?"
    R2_persist = R^2 of carrying each patient's first value forward (a naive "no change" model)

Validation:
    --cv K       K-fold split by PATIENT. Each fold refits K, r and alpha on the training patients
                 and scores the held-out patients. The baseline mean comes from the training patients
                 too. Test errors are pooled over folds into one out-of-sample R^2 (parameters are not
                 averaged; the reported parameters come from the fit on all patients).
    --bootstrap N  resample patients with replacement N times and refit everything ->
                 95% intervals for K, r, alpha, S*, P*, R^2.

Outputs (results/age_groups/r_<r-mode>/):
    params.csv               best fit per group x mode on all patients, with R^2
    cv_folds.csv, cv_summary.csv
    bootstrap.csv, bootstrap_summary.csv
    params.json              fitted parameters, read by the fixed-point step

Usage (from the CF_Math folder):
    python age_groups/fit_by_age_group.py                       # fits + 5-fold CV + 200 bootstraps
    python age_groups/fit_by_age_group.py --bootstrap 0 --cv 0  # fits only (~1 min)
    python age_groups/fit_by_age_group.py --r-mode shared       # one r per species, K and alpha by age
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
for sub in ("model", "growth_rates", "alphas"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from baseline_model import calculate_stability  # noqa: E402
from fit_utils import (DATA_PATH, RESULTS, coexistence_point, coinfected_trajectories,  # noqa: E402
                       load_data, simulate_lv, single_species_stretches, write_json)
from fit_growth_rates import R_MAX, R_MIN, fit_logistic, logistic_loss  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from fit_alphas_staged import BOUNDS, constraints, is_feasible, make_starts  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "age_groups")
GROUPS = {"all": (0, np.inf), "pediatric": (0, 18), "adult": (18, np.inf)}
MODES = ("coinfected", "full")
MIN_SAMPLES = 3      # per co-infected trajectory
MIN_STRETCH = 3      # per single-species stretch


def split_groups(df):
    return {g: df[(df.age_years >= lo) & (df.age_years < hi)] for g, (lo, hi) in GROUPS.items()}


# ---------------- Stage 1: K ----------------
def fit_K(df):
    out = {}
    for sp, col, name in (("PA", "P", "K_p"), ("SA", "S", "K_s")):
        peaks = df[df.state == sp].groupby(["dataset", "subject"])[col].max()
        out[name] = float(peaks.median()) if len(peaks) else np.nan
        out[f"n_{name}"] = int(len(peaks))
    return out


# ---------------- Stage 2: r ----------------
def fit_r(df, K_s, K_p):
    out = {}
    for sp, K, name in (("PA", K_p, "r_p"), ("SA", K_s, "r_s")):
        st = [s for s in single_species_stretches(df, sp, MIN_STRETCH) if np.ptp(s["t"]) > 0]
        out[f"n_stretch_{sp}"] = len(st)
        if not st or not np.isfinite(K):
            out[name], out[f"{name}_at_bound"] = np.nan, False
            continue
        r, at_bound = fit_logistic(K, st, "squared")
        out[name], out[f"{name}_at_bound"] = r, bool(at_bound)
    return out


def fit_r_shared(dfs, Ks):
    """One r per species shared by the age groups; each stretch uses its own group's K."""
    out = {}
    for sp, kname, name in (("PA", "K_p", "r_p"), ("SA", "K_s", "r_s")):
        sets = [(Ks[g][kname], [s for s in single_species_stretches(d, sp, MIN_STRETCH) if np.ptp(s["t"]) > 0])
                for g, d in dfs.items()]
        f = lambda lg: sum(logistic_loss(np.exp(lg), K, st, "squared") for K, st in sets if st)
        grid = np.linspace(np.log(R_MIN), np.log(R_MAX), 241)
        i = int(np.argmin([f(g) for g in grid]))
        res = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 240)]), method="bounded")
        out[name] = float(np.exp(res.x))
        out[f"{name}_at_bound"] = bool(np.isclose(out[name], R_MIN, rtol=1e-3) or np.isclose(out[name], R_MAX, rtol=1e-3))
    return out


# ---------------- Stage 3: alpha ----------------
def predict(theta, trajs):
    """Model predictions for every trajectory, or None if the solver failed."""
    out = []
    for t, S, P in trajs:
        y = simulate_lv(theta, t, [S[0], P[0]])
        if y is None:
            return None
        out.append(y)
    return out


def alpha_loss(a, fixed, trajs):
    preds = predict((*fixed, a[0], a[1]), trajs)
    if preds is None:
        return 1e10
    return sum(np.sum((S - y[0]) ** 2) + np.sum((P - y[1]) ** 2) for (_t, S, P), y in zip(trajs, preds))


def fit_alpha(trajs, fixed, n_starts, seed, warm=None):
    r_s, r_p, K_s, K_p = fixed
    starts = make_starts(n_starts, K_s, K_p, seed)
    if warm is not None and is_feasible(warm, K_s, K_p):
        starts = [list(warm)] + starts[:-1]
    best = None
    for x0 in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(alpha_loss, x0, args=(fixed, trajs), method="SLSQP", bounds=BOUNDS,
                           constraints=constraints(K_s, K_p), options={"maxiter": 100})
        ok = is_feasible(res.x, K_s, K_p)
        key = (not ok, not res.success, res.fun)        # feasible + converged first, then loss
        if best is None or key < best[0]:
            best = (key, res)
    res = best[1]
    return {"alpha_sp": float(res.x[0]), "alpha_ps": float(res.x[1]),
            "feasible": bool(is_feasible(res.x, K_s, K_p)), "success": bool(res.success)}


# ---------------- Scores ----------------
def sse_parts(theta, trajs, S_ref, P_ref):
    """SSE of the LV prediction and of a constant (S_ref, P_ref) prediction, scored samples only."""
    preds = predict(theta, trajs)
    if preds is None:
        return None
    S = np.concatenate([S[1:] for _t, S, _P in trajs])
    P = np.concatenate([P[1:] for _t, _S, P in trajs])
    Sh = np.concatenate([y[0][1:] for y in preds])
    Ph = np.concatenate([y[1][1:] for y in preds])
    return {"sse_S": np.sum((S - Sh) ** 2), "sse_P": np.sum((P - Ph) ** 2),
            "sst_S": np.sum((S - S_ref) ** 2), "sst_P": np.sum((P - P_ref) ** 2), "n": len(S)}


def scored_means(trajs):
    S = np.concatenate([S[1:] for _t, S, _P in trajs])
    P = np.concatenate([P[1:] for _t, _S, P in trajs])
    return float(S.mean()), float(P.mean())


def r2_from(parts):
    return {"R2": 1 - (parts["sse_S"] + parts["sse_P"]) / (parts["sst_S"] + parts["sst_P"]),
            "R2_S": 1 - parts["sse_S"] / parts["sst_S"],
            "R2_P": 1 - parts["sse_P"] / parts["sst_P"]}


# ---------------- One full staged fit on a data set ----------------
def fit_everything(df, n_starts, seed, warm=None):
    """Returns {(group, mode): row} for every group and mode that can be fitted."""
    rows = {}
    dfs = split_groups(df)
    Ks = {g: fit_K(d) for g, d in dfs.items()}
    if R_SHARED:
        sub = {g: d for g, d in dfs.items() if g != "all"}
        shared = fit_r_shared(sub, Ks)
    for g, dg in dfs.items():
        K = Ks[g]
        r = fit_r(dg, K["K_s"], K["K_p"])          # also counts the stretches
        if R_SHARED and g != "all":
            r.update(shared)
        fixed = (r["r_s"], r["r_p"], K["K_s"], K["K_p"])
        if not np.all(np.isfinite(fixed)):
            continue
        for m in MODES:
            trajs = coinfected_trajectories(dg, m, MIN_SAMPLES)
            if not trajs:
                continue
            a = fit_alpha(trajs, fixed, n_starts, seed, None if warm is None else warm.get((g, m)))
            theta = (*fixed, a["alpha_sp"], a["alpha_ps"])
            S_star, P_star = coexistence_point(K["K_s"], K["K_p"], a["alpha_sp"], a["alpha_ps"])
            _eig, verdict = calculate_stability(S_star, P_star, *theta)
            row = {"group": g, "mode": m, **K, **r, **a, "S_star": S_star, "P_star": P_star,
                   "stability": verdict, "n_patients": len(trajs),
                   "n_scored": sum(len(t) - 1 for t, _S, _P in trajs)}
            parts = sse_parts(theta, trajs, *scored_means(trajs))
            if parts is not None:
                row.update(r2_from(parts))
                eq = sse_parts(theta, trajs, S_star, P_star)
                row["R2_vs_eq"] = 1 - (parts["sse_S"] + parts["sse_P"]) / (eq["sst_S"] + eq["sst_P"])
                row["sse"] = parts["sse_S"] + parts["sse_P"]
                carry = sum(np.sum((S[1:] - S[0]) ** 2) + np.sum((P[1:] - P[0]) ** 2) for _t, S, P in trajs)
                row["R2_persist"] = 1 - carry / (parts["sst_S"] + parts["sst_P"])   # baseline: first value carried forward
            rows[(g, m)] = row
    return rows


# ---------------- Workers ----------------
_df = None
R_SHARED = False


def _init(path, r_shared):
    global _df, R_SHARED
    _df = load_data(path)
    R_SHARED = r_shared


def patient_ids(df):
    return (df["dataset"] + "|" + df["subject"].astype(str)).to_numpy()


def job_main(n_starts, seed):
    return list(fit_everything(_df, n_starts, seed).values())


def job_cv(fold, n_folds, cv_seed, n_starts, seed, warm):
    ids = patient_ids(_df)
    uniq = np.unique(ids)
    rng = np.random.default_rng(cv_seed)
    fold_of = dict(zip(rng.permutation(uniq), np.arange(len(uniq)) % n_folds))
    in_test = np.array([fold_of[i] == fold for i in ids])
    train, test = _df[~in_test], _df[in_test]
    fits = fit_everything(train, n_starts, seed, warm)
    test_groups, train_groups = split_groups(test), split_groups(train)
    out = []
    for (g, m), row in fits.items():
        te = coinfected_trajectories(test_groups[g], m, MIN_SAMPLES)
        tr = coinfected_trajectories(train_groups[g], m, MIN_SAMPLES)
        if not te:
            continue
        theta = (row["r_s"], row["r_p"], row["K_s"], row["K_p"], row["alpha_sp"], row["alpha_ps"])
        parts = sse_parts(theta, te, *scored_means(tr))        # baseline mean from TRAINING patients
        if parts is None:
            continue
        out.append({"fold": fold, "group": g, "mode": m, "n_test_patients": len(te),
                    "alpha_sp": row["alpha_sp"], "alpha_ps": row["alpha_ps"],
                    "r_s": row["r_s"], "r_p": row["r_p"], "K_s": row["K_s"], "K_p": row["K_p"], **parts})
    return out


def job_boot(b, boot_seed, n_starts, seed, warm):
    rng = np.random.default_rng([boot_seed, b])
    ids = patient_ids(_df)
    uniq = np.unique(ids)
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    groups = {i: idx for i, idx in pd.Series(np.arange(len(ids))).groupby(ids)}
    parts = []
    for k, pid in enumerate(pick):                    # duplicates get a new subject label
        d = _df.iloc[groups[pid].to_numpy()].copy()
        d["subject"] = d["subject"].astype(str) + f"#{k}"
        parts.append(d)
    boot = pd.concat(parts).sort_values(["dataset", "subject", "age_years"]).reset_index(drop=True)
    return [{"boot": b, **row} for row in fit_everything(boot, n_starts, seed, warm).values()]


# ---------------- Main ----------------
def summarize_boot(boot):
    cols = ["K_s", "K_p", "r_s", "r_p", "alpha_sp", "alpha_ps", "S_star", "P_star", "R2", "R2_vs_eq", "R2_persist"]
    rows = []
    for (g, m), d in boot.groupby(["group", "mode"], sort=False):
        for c in cols:
            v = d[c].dropna()
            rows.append({"group": g, "mode": m, "param": c, "n_boot": len(v), "median": v.median(),
                         "ci_low": v.quantile(0.025), "ci_high": v.quantile(0.975)})
        rows.append({"group": g, "mode": m, "param": "frac_stable_coexistence", "n_boot": len(d),
                     "median": float((d.stability == "Stable").mean()), "ci_low": np.nan, "ci_high": np.nan})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--starts", type=int, default=8, help="alpha starting points for the main fit (default 8)")
    p.add_argument("--resample-starts", type=int, default=3,
                   help="starting points per CV / bootstrap refit; the main fit's alphas are always one")
    p.add_argument("--cv", type=int, default=5, help="number of patient folds, 0 = skip (default 5)")
    p.add_argument("--bootstrap", type=int, default=200, help="bootstrap replicates, 0 = skip (default 200)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 61))
    p.add_argument("--r-mode", choices=["group", "shared"], default="group",
                   help="group = own r per age group; shared = one r per species for both age groups, "
                        "fitted on all stretches with each group's K (K and alpha still by group)")
    p.add_argument("--data", default=DATA_PATH)
    args = p.parse_args()
    global OUT_DIR
    OUT_DIR = os.path.join(RESULTS, "age_groups", f"r_{args.r_mode}")
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.set_option("display.width", 250)
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.data, args.r_mode == "shared")) as pool:
        # ---- main fit on all patients ----
        main_rows = pool.submit(job_main, args.starts, args.seed).result()
        params = pd.DataFrame(main_rows)
        params.to_csv(os.path.join(OUT_DIR, "params.csv"), index=False)
        write_json(os.path.join(OUT_DIR, "params.json"),
                   {f"{r['group']}_{r['mode']}": {k: r[k] for k in
                    ("r_s", "r_p", "K_s", "K_p", "alpha_sp", "alpha_ps")} for r in main_rows})
        warm = {(r["group"], r["mode"]): (r["alpha_sp"], r["alpha_ps"]) for r in main_rows}
        show = ["group", "mode", "K_s", "K_p", "r_s", "r_p", "alpha_sp", "alpha_ps", "S_star", "P_star",
                "stability", "n_patients", "n_scored", "R2", "R2_S", "R2_P", "R2_vs_eq", "R2_persist"]
        print("MAIN FIT (all patients)\n" + params[show].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print(f"  stretches per group: " + ", ".join(
            f"{r['group']} PA {r['n_stretch_PA']} / SA {r['n_stretch_SA']}"
            for r in main_rows if r["mode"] == "full"))
        print(f"  ({time.time() - t0:.0f}s)\n", flush=True)

        # ---- cross-validation ----
        if args.cv:
            futs = [pool.submit(job_cv, f, args.cv, args.seed, args.resample_starts, args.seed, warm)
                    for f in range(args.cv)]
            cv = pd.DataFrame([row for f in as_completed(futs) for row in f.result()])
            cv.to_csv(os.path.join(OUT_DIR, "cv_folds.csv"), index=False)
            summ = []
            for (g, m), d in cv.groupby(["group", "mode"], sort=False):
                tot = d[["sse_S", "sse_P", "sst_S", "sst_P", "n"]].sum()
                summ.append({"group": g, "mode": m, "folds": len(d), "n_test_samples": int(tot["n"]),
                             **{f"cv_{k}": v for k, v in r2_from(tot).items()},
                             "alpha_sp_fold_range": f"{d.alpha_sp.min():.3g}-{d.alpha_sp.max():.3g}",
                             "alpha_ps_fold_range": f"{d.alpha_ps.min():.3g}-{d.alpha_ps.max():.3g}"})
            summ = pd.DataFrame(summ).merge(params[["group", "mode", "R2"]].rename(columns={"R2": "in_sample_R2"}))
            summ.to_csv(os.path.join(OUT_DIR, "cv_summary.csv"), index=False)
            print(f"{args.cv}-FOLD PATIENT CROSS-VALIDATION (out-of-sample, pooled over folds)\n"
                  + summ.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
            print(f"  ({time.time() - t0:.0f}s)\n", flush=True)

        # ---- bootstrap ----
        if args.bootstrap:
            futs = [pool.submit(job_boot, b, args.seed, args.resample_starts, args.seed, warm)
                    for b in range(args.bootstrap)]
            rows = []
            for i, f in enumerate(as_completed(futs), 1):
                rows += f.result()
                if i % 20 == 0 or i == args.bootstrap:
                    print(f"  bootstrap {i}/{args.bootstrap}  ({time.time() - t0:.0f}s)", flush=True)
            boot = pd.DataFrame(rows)
            boot.to_csv(os.path.join(OUT_DIR, "bootstrap.csv"), index=False)
            bs = summarize_boot(boot)
            bs.to_csv(os.path.join(OUT_DIR, "bootstrap_summary.csv"), index=False)
            wide = bs.assign(ci=lambda d: d.apply(
                lambda r: f"{r['median']:.3g} [{r.ci_low:.3g}, {r.ci_high:.3g}]" if pd.notna(r.ci_low)
                else f"{r['median']:.2f}", axis=1)).pivot(index="param", columns=["group", "mode"], values="ci")
            print("\nBOOTSTRAP (median [95% interval])\n" + wide.to_string())

    print(f"\nSaved to {OUT_DIR}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
