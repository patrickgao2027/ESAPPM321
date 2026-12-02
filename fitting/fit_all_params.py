"""
Fit all six competition-model parameters (r_s, r_p, K_s, K_p, alpha_sp, alpha_ps)
from many random starting points, one starting point per CPU core at a time.

Constraints:
    r_s, r_p > 0
    K_s > 0,  K_p > K_s           (Pseudomonas has the larger carrying capacity;
                                   no upper limit on K_p, so K_p / K_s is unbounded)
    0 <= alpha_sp, alpha_ps <= 20
    alpha_sp * alpha_ps < 1       (stability of coexistence)
    alpha_sp * K_p / K_s < 1      (S* > 0)   } positive coexistence point
    alpha_ps * K_s / K_p < 1      (P* > 0)   }

Usage (from the CF_Math folder):
    python fitting/fit_all_params.py                      # one start per core
    python fitting/fit_all_params.py --starts 32 --maxiter 200
    python fitting/fit_all_params.py --workers 4 --out my_fits.csv
    python fitting/fit_all_params.py --loss log                 # squared error on log scale
    python fitting/fit_all_params.py --loss log --pseudocount 1e-4
"""

import os

# One thread per process so the worker processes don't fight over cores.
# Must be set before numpy/scipy are imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))
from baseline_model import competition_model  # noqa: E402

DATA_PATH = os.path.join(ROOT, "processed", "clean", "pa_sa_fit.csv")
FITS_DIR = os.path.join(ROOT, "results", "fits")

NAMES = ["r_s", "r_p", "K_s", "K_p", "alpha_sp", "alpha_ps"]

# ---------------- Constraints ----------------
EPS = 1e-6
#          r_s        r_p        K_s        K_p          alpha_sp  alpha_ps
BOUNDS = [(EPS, 5),  (EPS, 5),  (EPS, 10), (EPS, None), (0, 20),  (0, 20)]
# r_s > 0, r_p > 0, K_s > 0 come from the EPS lower bounds
# K_p has no upper bound (None), so the ratio K_p / K_s can grow without limit


def kp_greater_than_ks(x):
    """K_p - K_s - EPS >= 0  ->  K_p > K_s."""
    return x[3] - x[2] - EPS


def stability(x):
    """alpha_sp * alpha_ps <= 1 - EPS  ->  product < 1."""
    return (1 - EPS) - x[4] * x[5]


def s_star_positive(x):
    """alpha_sp * K_p / K_s < 1  ->  S* > 0 (given alpha_sp * alpha_ps < 1)."""
    return (1 - EPS) - x[4] * x[3] / x[2]


def p_star_positive(x):
    """alpha_ps * K_s / K_p < 1  ->  P* > 0 (given alpha_sp * alpha_ps < 1)."""
    return (1 - EPS) - x[5] * x[2] / x[3]


CONSTRAINTS = [
    {"type": "ineq", "fun": kp_greater_than_ks},
    {"type": "ineq", "fun": stability},
    {"type": "ineq", "fun": s_star_positive},
    {"type": "ineq", "fun": p_star_positive},
]


def is_feasible(x):
    in_bounds = all((lo is None or v >= lo) and (hi is None or v <= hi)
                    for v, (lo, hi) in zip(x, BOUNDS))
    return (in_bounds and x[3] > x[2] and x[4] * x[5] < 1
            and x[4] * x[3] / x[2] < 1 and x[5] * x[2] / x[3] < 1)


# ---------------- Starting points ----------------
def make_starts(n, seed):
    """First start is a hand-picked guess; the rest are random.
    Every start satisfies all constraints."""
    rng = np.random.default_rng(seed)
    starts = [[0.4, 0.3, 1.0, 2.0, 0.25, 0.5]]   # a_sp*K_p/K_s = 0.5, a_ps*K_s/K_p = 0.25
    while len(starts) < n:
        r_s, r_p = rng.uniform(0.05, 2, size=2)
        K_s = rng.uniform(0.05, 1)
        ratio = np.exp(rng.uniform(np.log(1.1), np.log(100)))      # K_p / K_s, log-spread
        K_p = K_s * ratio                                          # K_p > K_s
        a_sp = rng.uniform(0.05, 0.95) / ratio                     # a_sp * K_p / K_s < 1
        a_ps = rng.uniform(0.05, 0.95) * min(ratio, 20)            # a_ps * K_s / K_p < 1, <= 20
        # both of the above together also give a_sp * a_ps < 1
        starts.append([r_s, r_p, K_s, K_p, a_sp, a_ps])
    return starts[:n]


# ---------------- Data ----------------
def load_subjects(path):
    """One (t, S, P) trajectory per subject, sorted by age."""
    pasa = pd.read_csv(path)
    pasa = pasa.sort_values(["dataset", "subject", "age_years"])
    subjects = []
    for (_ds, _subj), g in pasa.groupby(["dataset", "subject"]):
        if len(g) < 3:
            continue
        t = g["age_years"].to_numpy()
        S = g["S"].to_numpy()
        P = g["P"].to_numpy()
        if S[0] == 0 and P[0] == 0:
            continue
        subjects.append((t, S, P))
    return subjects


# Each worker process loads the data once, here, and remembers which loss to use.
_subjects = None
_loss_type = "squared"
_pseudocount = 0.0


def _init_worker(path, loss_type, pseudocount):
    global _subjects, _loss_type, _pseudocount
    _subjects = load_subjects(path)
    _loss_type = loss_type
    _pseudocount = pseudocount


def count_zeros(subjects):
    S_all = np.concatenate([S for _t, S, _P in subjects])
    P_all = np.concatenate([P for _t, _S, P in subjects])
    return (S_all == 0).sum(), (P_all == 0).sum(), len(S_all)


def residual_sum(S, P, y):
    """Sum of squared residuals for one subject, on the chosen scale."""
    if _loss_type == "log":
        # squared error between log(data) and log(model); model clipped at 0 first
        S_hat = np.maximum(y[0], 0)
        P_hat = np.maximum(y[1], 0)
        c = _pseudocount
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sum((np.log(S + c) - np.log(S_hat + c)) ** 2
                          + (np.log(P + c) - np.log(P_hat + c)) ** 2)
    return np.sum((S - y[0]) ** 2 + (P - y[1]) ** 2)


# ---------------- Model + loss ----------------
def rhs(t, y, r_s, r_p, K_s, K_p, a_sp, a_ps):
    """Treat negative populations as 0 so the solver can't blow up."""
    return competition_model(t, np.maximum(y, 0), r_s, r_p, K_s, K_p, a_sp, a_ps)


def simulate(theta, t, y0):
    r_s, r_p, K_s, K_p, a_sp, a_ps = theta
    t_u, inv = np.unique(t, return_inverse=True)      # handle repeated timepoints
    if len(t_u) == 1:
        return np.tile(np.array(y0)[:, None], len(t))
    sol = solve_ivp(rhs, (t_u[0], t_u[-1]), y0, t_eval=t_u,
                    args=(r_s, r_p, K_s, K_p, a_sp, a_ps), method="LSODA")
    if not sol.success or sol.y.shape[1] != len(t_u) or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y[:, inv]                               # rows: [S, P]


def loss_function(theta, subjects):
    total = 0.0
    for t, S, P in subjects:
        y = simulate(theta, t, [S[0], P[0]])           # IC = first observation, (S, P)
        if y is None:
            return 1e10
        total += residual_sum(S, P, y)
    return total


def fit_one_start(i, x0, maxiter):
    """Runs inside a worker process. Never raises: a failed start is returned as a row."""
    t0 = time.time()
    row = {"start": i}
    try:
        res = minimize(loss_function, x0, args=(_subjects,), method="SLSQP",
                       bounds=BOUNDS, constraints=CONSTRAINTS,
                       options={"maxiter": maxiter})
        row.update({"loss": res.fun, "feasible": is_feasible(res.x),
                    "success": res.success, "message": res.message})
        row.update(dict(zip(NAMES, res.x)))
        r_s, r_p, K_s, K_p, a_sp, a_ps = res.x
        row["alpha_product"] = a_sp * a_ps
        den = 1 - a_sp * a_ps
        row["S_star"] = (K_s - a_sp * K_p) / den if den != 0 else np.nan
        row["P_star"] = (K_p - a_ps * K_s) / den if den != 0 else np.nan
    except Exception as e:                      # keep the other starts going
        row.update({"loss": np.inf, "feasible": False, "success": False,
                    "message": f"ERROR: {type(e).__name__}: {e}"})
        row.update({n: np.nan for n in NAMES})
        for k in ("alpha_product", "S_star", "P_star"):
            row[k] = np.nan
    row["seconds"] = round(time.time() - t0, 1)
    row.update({f"x0_{n}": v for n, v in zip(NAMES, x0)})
    return row


# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="number of CPU processes (default: all cores)")
    parser.add_argument("--starts", type=int, default=None,
                        help="number of starting points (default: one per worker)")
    parser.add_argument("--maxiter", type=int, default=100,
                        help="max SLSQP iterations per start (default: 100)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for starting points (default: 0)")
    parser.add_argument("--data", default=DATA_PATH, help="path to pa_sa_fit.csv")
    parser.add_argument("--loss", choices=["squared", "log"], default="squared",
                        help="squared = (data - model)^2; "
                             "log = (log(data + c) - log(model + c))^2 (default: squared)")
    parser.add_argument("--pseudocount", type=float, default=1e-5,
                        help="c added inside the logs for --loss log (default: 1e-5)")
    parser.add_argument("--out", default=None,
                        help="where to save the results table "
                             "(default: results/fits/fits_all_params_<loss>.csv)")
    args = parser.parse_args()
    if args.out is None:
        args.out = f"fits_all_params_{args.loss}.csv"
    if not os.path.isabs(args.out) and not os.path.dirname(args.out):
        args.out = os.path.join(FITS_DIR, args.out)      # bare file names go to results/fits/
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # Check the data loads here, so a bad path gives a clear error instead of a crashed worker
    subjects = load_subjects(args.data)
    n_subjects = len(subjects)
    if n_subjects == 0:
        raise SystemExit(f"No usable subjects found in {args.data}")
    print(f"Loss: {args.loss}" + (f" (pseudocount c = {args.pseudocount})"
                                  if args.loss == "log" else ""))
    if args.loss == "log" and args.pseudocount == 0:
        zS, zP, n = count_zeros(subjects)
        if zS or zP:
            print(f"WARNING: {zS}/{n} S values and {zP}/{n} P values are exactly 0. "
                  f"log(0) = -inf, so with c = 0 the loss will be inf/nan.")

    n_workers = max(1, args.workers or 1)
    if os.name == "nt":
        n_workers = min(n_workers, 61)          # Windows limit for ProcessPoolExecutor
    n_starts = args.starts or n_workers
    n_procs = min(n_workers, n_starts)
    starts = make_starts(n_starts, args.seed)
    print(f"{n_subjects} subjects | fitting {n_starts} starting points on {n_procs} processes "
          f"({os.cpu_count()} cores available), maxiter={args.maxiter}")

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=n_procs,
                             initializer=_init_worker,
                             initargs=(args.data, args.loss, args.pseudocount)) as pool:
        futures = [pool.submit(fit_one_start, i, x0, args.maxiter)
                   for i, x0 in enumerate(starts)]
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(f"  start {row['start']:>3}: loss={row['loss']:.3f}  "
                  f"feasible={row['feasible']}  success={row['success']}  "
                  f"({row['seconds']}s, {len(rows)}/{n_starts} done)", flush=True)
            if str(row["message"]).startswith("ERROR"):
                print(f"      {row['message']}", flush=True)
            # Save after every finished start, so stopping early keeps what's done
            pd.DataFrame(rows).sort_values("loss").to_csv(args.out, index=False)

    fits = pd.DataFrame(rows).sort_values("loss").reset_index(drop=True)
    fits.to_csv(args.out, index=False)

    show = (["start", "loss", "feasible", "success"] + NAMES
            + ["alpha_product", "S_star", "P_star"])
    print("\nAll starts (best first):")
    print(fits[show].to_string())

    ok = fits[fits["feasible"] & fits["success"]]
    if ok.empty:
        print("\nNo start both converged and ended inside the constraints.")
    else:
        best = ok.iloc[0]
        print("\nBest feasible, converged fit:")
        print(best[NAMES].to_string())
        print(f"loss: {best['loss']:.4f} | alpha product: {best['alpha_product']:.4f}")
        print(f"coexistence point: S* = {best['S_star']:.4g}, P* = {best['P_star']:.4g}")
    print(f"\nSaved to {args.out}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":      # required on Windows for multiprocessing
    main()
