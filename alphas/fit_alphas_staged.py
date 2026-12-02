"""
Step 3 of the staged fit: competition coefficients alpha_sp and alpha_ps.

r_s, r_p (step 2) and K_s, K_p (step 1) are held fixed; only the alphas are fitted,
using patients infected with both species at some point.

Data modes (--mode):
    coinfected  only samples where both are present (state == "both"); patients need >= 3
    full        every sample from a patient's first co-infected sample onward, including
                later single-species stretches (they show one species pushing out the other)
    both        run both and compare (default)

Constraints (as in fitting/):
    0 <= alpha_sp, alpha_ps <= 20
    alpha_sp * alpha_ps < 1        stable coexistence
    alpha_sp * K_p / K_s < 1       S* > 0
    alpha_ps * K_s / K_p < 1       P* > 0

Outputs:
    results/alphas/alphas_<mode>.csv       every starting point, best first
    results/alphas/alphas_comparison.csv   best fit per mode, side by side

Usage (from the CF_Math folder; run steps 1 and 2 first):
    python alphas/fit_alphas_staged.py --starts 8
    python alphas/fit_alphas_staged.py --mode coinfected --loss log --pseudocount 1e-4
    python alphas/fit_alphas_staged.py --r-s 0.5 --r-p 0.8 --K-s 0.42 --K-p 0.67
"""

import os

# One thread per process so the worker processes don't fight over cores.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from baseline_model import calculate_stability  # noqa: E402
from fit_utils import (DATA_PATH, K_JSON, R_JSON, RESULTS, coexistence_point,  # noqa: E402
                       coinfected_trajectories, load_data, read_json, residual_sum, simulate_lv)

OUT_DIR = os.path.join(RESULTS, "alphas")
EPS = 1e-6
BOUNDS = [(0, 20), (0, 20)]
MODES = ("coinfected", "full")


# ---------------- Constraints ----------------
def stability(x, K_s, K_p):
    return (1 - EPS) - x[0] * x[1]


def s_star_positive(x, K_s, K_p):
    return (1 - EPS) - x[0] * K_p / K_s


def p_star_positive(x, K_s, K_p):
    return (1 - EPS) - x[1] * K_s / K_p


def constraints(K_s, K_p):
    return [{"type": "ineq", "fun": f, "args": (K_s, K_p)}
            for f in (stability, s_star_positive, p_star_positive)]


def is_feasible(x, K_s, K_p):
    return (all(lo <= v <= hi for v, (lo, hi) in zip(x, BOUNDS))
            and x[0] * x[1] < 1 and x[0] * K_p / K_s < 1 and x[1] * K_s / K_p < 1)


def make_starts(n, K_s, K_p, seed):
    """Every start satisfies all constraints. First start sits halfway to each alpha's limit."""
    rng = np.random.default_rng(seed)
    cap_sp, cap_ps = min(K_s / K_p, 20), min(K_p / K_s, 20)
    starts = [[0.5 * cap_sp, 0.5 * cap_ps]]
    while len(starts) < n:
        u = rng.uniform(0.05, 0.95, size=2)
        starts.append([u[0] * cap_sp, u[1] * cap_ps])
    return starts[:n]


# ---------------- Worker state ----------------
_trajs = {}
_fixed = None          # (r_s, r_p, K_s, K_p)
_loss = ("squared", 1e-5)


def _init_worker(data_path, min_samples, fixed, loss, c):
    global _trajs, _fixed, _loss
    df = load_data(data_path)
    _trajs = {m: coinfected_trajectories(df, m, min_samples) for m in MODES}
    _fixed = fixed
    _loss = (loss, c)


def loss_function(alphas, trajs):
    r_s, r_p, K_s, K_p = _fixed
    theta = (r_s, r_p, K_s, K_p, alphas[0], alphas[1])
    total = 0.0
    for t, S, P in trajs:
        y = simulate_lv(theta, t, [S[0], P[0]])
        if y is None:
            return 1e10
        total += residual_sum(S, y[0], *_loss) + residual_sum(P, y[1], *_loss)
    return total


def fit_one(mode, i, x0, maxiter):
    """Runs inside a worker process. Never raises: a failed start is returned as a row."""
    r_s, r_p, K_s, K_p = _fixed
    t0 = time.time()
    row = {"mode": mode, "start": i, "x0_alpha_sp": x0[0], "x0_alpha_ps": x0[1]}
    try:
        res = minimize(loss_function, x0, args=(_trajs[mode],), method="SLSQP",
                       bounds=BOUNDS, constraints=constraints(K_s, K_p),
                       options={"maxiter": maxiter})
        a_sp, a_ps = res.x
        S_star, P_star = coexistence_point(K_s, K_p, a_sp, a_ps)
        _eig, verdict = calculate_stability(S_star, P_star, r_s, r_p, K_s, K_p, a_sp, a_ps)
        row.update({"loss": res.fun, "feasible": is_feasible(res.x, K_s, K_p),
                    "success": res.success, "message": res.message,
                    "alpha_sp": a_sp, "alpha_ps": a_ps, "alpha_product": a_sp * a_ps,
                    "S_star": S_star, "P_star": P_star, "stability": verdict})
    except Exception as e:                      # keep the other starts going
        row.update({"loss": np.inf, "feasible": False, "success": False,
                    "message": f"ERROR: {type(e).__name__}: {e}",
                    "alpha_sp": np.nan, "alpha_ps": np.nan, "alpha_product": np.nan,
                    "S_star": np.nan, "P_star": np.nan, "stability": ""})
    row["seconds"] = round(time.time() - t0, 1)
    return row


# ---------------- Baselines ----------------
def baselines(trajs, S_star, P_star):
    """Constant predictions to compare the LV fit against (scored samples only)."""
    S_all = np.concatenate([S[1:] for _t, S, _P in trajs])
    P_all = np.concatenate([P[1:] for _t, _S, P in trajs])
    return {"baseline_equilibrium": (S_star, P_star),
            "baseline_mean": (float(S_all.mean()), float(P_all.mean()))}


def baseline_loss(trajs, S_hat, P_hat, loss, c):
    total = 0.0
    for _t, S, P in trajs:
        total += (residual_sum(S[1:], np.full(len(S) - 1, S_hat), loss, c)
                  + residual_sum(P[1:], np.full(len(P) - 1, P_hat), loss, c))
    return total


# ---------------- Main ----------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=list(MODES) + ["both"], default="both")
    p.add_argument("--min-samples", type=int, default=3,
                   help="minimum scored samples per patient (default: 3)")
    p.add_argument("--workers", type=int, default=os.cpu_count(),
                   help="number of CPU processes (default: all cores)")
    p.add_argument("--starts", type=int, default=None,
                   help="starting points per mode (default: one per worker)")
    p.add_argument("--maxiter", type=int, default=100, help="max SLSQP iterations (default: 100)")
    p.add_argument("--seed", type=int, default=0, help="random seed for starting points")
    p.add_argument("--loss", choices=["squared", "log"], default="squared")
    p.add_argument("--pseudocount", type=float, default=1e-5, help="c for --loss log (default: 1e-5)")
    p.add_argument("--r-s", type=float, default=None, help="override r_s from step 2")
    p.add_argument("--r-p", type=float, default=None, help="override r_p from step 2")
    p.add_argument("--K-s", type=float, default=None, help="override K_s from step 1")
    p.add_argument("--K-p", type=float, default=None, help="override K_p from step 1")
    p.add_argument("--data", default=DATA_PATH, help="path to pa_sa_fit.csv")
    args = p.parse_args()

    # Fixed parameters from earlier steps, unless overridden
    r_from_file = args.r_s is None or args.r_p is None
    K_overridden = args.K_s is not None or args.K_p is not None
    if r_from_file:
        r = read_json(R_JSON, "growth_rates/fit_growth_rates.py")
        args.r_s = r["r_s"] if args.r_s is None else args.r_s
        args.r_p = r["r_p"] if args.r_p is None else args.r_p
    if args.K_s is None or args.K_p is None:
        K = read_json(K_JSON, "carrying_capacity/find_K.py")
        args.K_s = K["K_s"] if args.K_s is None else args.K_s
        args.K_p = K["K_p"] if args.K_p is None else args.K_p

    # r from step 2 was fitted with a specific K; make sure we're using that same K
    if r_from_file and "K_s" in r and "K_p" in r:
        same_K = np.isclose(r["K_s"], args.K_s) and np.isclose(r["K_p"], args.K_p)
        if not same_K:
            msg = (f"r in {R_JSON} was fitted with K_s = {r['K_s']:.4g}, K_p = {r['K_p']:.4g}, "
                   f"but this run uses K_s = {args.K_s:.4g}, K_p = {args.K_p:.4g}.")
            if K_overridden:
                print(f"WARNING: {msg} Continuing because K was set on the command line.")
            else:
                raise SystemExit(f"{msg}\nK_selected.json changed after the growth rates were fitted. "
                                 "Rerun growth_rates/fit_growth_rates.py, or pass --K-s/--K-p.")
    fixed = (args.r_s, args.r_p, args.K_s, args.K_p)
    print(f"Fixed: r_s = {args.r_s:.4g}, r_p = {args.r_p:.4g} (per year), "
          f"K_s = {args.K_s:.4g}, K_p = {args.K_p:.4g}")
    print(f"Loss: {args.loss}" + (f" (c = {args.pseudocount})" if args.loss == "log" else ""))

    modes = list(MODES) if args.mode == "both" else [args.mode]
    df = load_data(args.data)
    info, trajs_by_mode = {}, {}
    for m in modes:
        trajs = coinfected_trajectories(df, m, args.min_samples)
        if not trajs:
            raise SystemExit(f"No patients qualify for mode '{m}'.")
        trajs_by_mode[m] = trajs
        n_samples = sum(len(t) for t, _S, _P in trajs)
        # Each patient's first sample is the starting point (always fit exactly), so it isn't scored
        info[m] = {"n_patients": len(trajs), "n_samples": n_samples,
                   "n_scored": n_samples - len(trajs)}
        print(f"  {m:<10} {info[m]['n_patients']:>3} patients, {n_samples:>4} samples "
              f"({info[m]['n_scored']} scored)")

    n_workers = max(1, args.workers or 1)
    if os.name == "nt":
        n_workers = min(n_workers, 61)          # Windows limit for ProcessPoolExecutor
    n_starts = args.starts or n_workers
    starts = make_starts(n_starts, args.K_s, args.K_p, args.seed)
    tasks = [(m, i, x0) for m in modes for i, x0 in enumerate(starts)]
    n_procs = min(n_workers, len(tasks))
    print(f"{n_starts} starts x {len(modes)} mode(s) = {len(tasks)} fits on {n_procs} processes\n")

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=n_procs, initializer=_init_worker,
                             initargs=(args.data, args.min_samples, fixed,
                                       args.loss, args.pseudocount)) as pool:
        futures = [pool.submit(fit_one, m, i, x0, args.maxiter) for m, i, x0 in tasks]
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(f"  {row['mode']:<10} start {row['start']:>3}: loss={row['loss']:.4f}  "
                  f"feasible={row['feasible']}  success={row['success']}  "
                  f"({row['seconds']}s, {len(rows)}/{len(tasks)})", flush=True)
            if str(row["message"]).startswith("ERROR"):
                print(f"      {row['message']}", flush=True)
            # Save after every finished fit, so stopping early keeps what's done
            part = pd.DataFrame(rows)
            for m in part["mode"].unique():
                part[part["mode"] == m].sort_values("loss").to_csv(
                    os.path.join(OUT_DIR, f"alphas_{m}.csv"), index=False)

    fits = pd.DataFrame(rows)
    best_rows = []
    for m in modes:
        f = fits[fits["mode"] == m].sort_values("loss").reset_index(drop=True)
        f.to_csv(os.path.join(OUT_DIR, f"alphas_{m}.csv"), index=False)
        ok = f[f["feasible"] & f["success"]]
        if ok.empty:
            print(f"\n{m}: no start both converged and stayed inside the constraints.")
            continue
        b = ok.iloc[0]
        n_scored = info[m]["n_scored"]
        common = {"mode": m, **info[m], "r_s": args.r_s, "r_p": args.r_p,
                  "K_s": args.K_s, "K_p": args.K_p, "loss_type": args.loss}
        best_rows.append({**common, "model": "LV fit",
                          "alpha_sp": b["alpha_sp"], "alpha_ps": b["alpha_ps"],
                          "alpha_product": b["alpha_product"],
                          "loss": b["loss"], "loss_per_sample": b["loss"] / n_scored,
                          "S_star": b["S_star"], "P_star": b["P_star"], "stability": b["stability"]})
        # Baselines: constant predictions scored on the same samples with the same loss
        for name, (S_hat, P_hat) in baselines(trajs_by_mode[m], b["S_star"], b["P_star"]).items():
            loss = baseline_loss(trajs_by_mode[m], S_hat, P_hat, args.loss, args.pseudocount)
            best_rows.append({**common, "model": name, "loss": loss,
                              "loss_per_sample": loss / n_scored,
                              "S_star": S_hat, "P_star": P_hat})

    if best_rows:
        comp = pd.DataFrame(best_rows)
        comp.to_csv(os.path.join(OUT_DIR, "alphas_comparison.csv"), index=False)
        show = ["mode", "model", "n_patients", "n_scored", "alpha_sp", "alpha_ps", "alpha_product",
                "loss", "loss_per_sample", "S_star", "P_star", "stability"]
        print("\nBest feasible, converged fit per mode, with constant-prediction baselines:")
        print(comp[show].to_string(index=False, float_format=lambda x: f"{x:.4g}", na_rep=""))
        print("\nloss_per_sample = loss / scored samples (each patient's first sample is the starting "
              "point and isn't scored).")
        print("Baselines predict the same S and P for every sample: baseline_equilibrium uses the "
              "fitted (S*, P*),\nbaseline_mean the average S and P. If the LV fit doesn't beat them, "
              "the dynamics add nothing.")
    print(f"\nSaved to {OUT_DIR}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":      # required on Windows for multiprocessing
    main()
