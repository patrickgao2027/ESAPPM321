"""
Fit alpha_sp and alpha_ps (competition coefficients) for each K_p / K_s ratio,
with r_s, r_p, K_s fixed. Same optimization as the fit cell in parameters.ipynb,
but each K ratio runs on its own CPU core.

Constraints:
    0 <= alpha_sp, alpha_ps <= 20
    alpha_sp * alpha_ps < 1   (stability of coexistence)
    alpha_sp * K_p / K_s < 1  (S* > 0)   } positive coexistence point
    alpha_ps * K_s / K_p < 1  (P* > 0)   }

Usage (from the CF_Math folder):
    python fitting/fit_alphas.py
    python fitting/fit_alphas.py --workers 4 --out my_fits.csv
    python fitting/fit_alphas.py --loss log                    # squared error on log scale
    python fitting/fit_alphas.py --loss log --pseudocount 1e-4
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

# ---------------- Fixed parameters ----------------
R_S = 0.4
R_P = 0.3
K_S = 1.0
K_RATIOS = [0.01, 1, 10, 25, 50, 75, 100]

# ---------------- Optimizer settings ----------------
EPS = 1e-6
X0 = [0.5, 0.5]                    # alpha_sp, alpha_ps starting guess (shrunk per K ratio if needed)
BOUNDS = [(0, 20), (0, 20)]


def stability(x):
    """SLSQP 'ineq' means fun(x) >= 0  ->  alpha_sp * alpha_ps <= 1 - EPS."""
    return (1 - EPS) - x[0] * x[1]


def s_star_positive(x, K_p):
    """alpha_sp * K_p / K_s < 1  ->  S* > 0 (given alpha_sp * alpha_ps < 1)."""
    return (1 - EPS) - x[0] * K_p / K_S


def p_star_positive(x, K_p):
    """alpha_ps * K_s / K_p < 1  ->  P* > 0 (given alpha_sp * alpha_ps < 1)."""
    return (1 - EPS) - x[1] * K_S / K_p


def build_constraints(K_p):
    """K_p changes per K ratio, so the S*/P* constraints take it as an argument."""
    return [{"type": "ineq", "fun": stability},
            {"type": "ineq", "fun": s_star_positive, "args": (K_p,)},
            {"type": "ineq", "fun": p_star_positive, "args": (K_p,)}]


def start_point(K_p):
    """X0 when it fits the constraints; otherwise halfway to each alpha's limit."""
    ratio = K_p / K_S
    a_sp = min(X0[0], 0.5 / ratio, 20)          # a_sp * K_p / K_s <= 0.5
    a_ps = min(X0[1], 0.5 * ratio, 20)          # a_ps * K_s / K_p <= 0.5
    return [a_sp, a_ps]                          # product <= 0.25 < 1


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
def simulate(theta, t, y0, K_p):
    a_sp, a_ps = theta
    t_u, inv = np.unique(t, return_inverse=True)      # handle repeated timepoints
    if len(t_u) == 1:
        return np.tile(np.array(y0)[:, None], len(t))
    sol = solve_ivp(competition_model, (t_u[0], t_u[-1]), y0, t_eval=t_u,
                    args=(R_S, R_P, K_S, K_p, a_sp, a_ps), method="LSODA")
    if not sol.success or sol.y.shape[1] != len(t_u):
        return None
    return sol.y[:, inv]                               # rows: [S, P]


def loss_function(theta, K_p, subjects):
    total = 0.0
    for t, S, P in subjects:
        y = simulate(theta, t, [S[0], P[0]], K_p)      # IC = first observation, (S, P)
        if y is None:
            return 1e10
        total += residual_sum(S, P, y)
    return total


def fit_one_ratio(ratio):
    """Runs inside a worker process."""
    K_p = ratio * K_S
    x0 = start_point(K_p)
    t0 = time.time()
    try:
        res = minimize(loss_function, x0, args=(K_p, _subjects), method="SLSQP",
                       bounds=BOUNDS, constraints=build_constraints(K_p))
        a_sp, a_ps = res.x
        loss, success, message = res.fun, res.success, res.message
    except Exception as e:                      # keep the other ratios going
        a_sp = a_ps = np.nan
        loss, success, message = np.inf, False, f"ERROR: {type(e).__name__}: {e}"
    den = 1 - a_sp * a_ps
    return {"K_ratio": ratio, "r_s": R_S, "r_p": R_P, "K_s": K_S, "K_p": K_p,
            "alpha_sp": a_sp, "alpha_ps": a_ps, "product": a_sp * a_ps,
            "S_star": (K_S - a_sp * K_p) / den if den != 0 else np.nan,
            "P_star": (K_p - a_ps * K_S) / den if den != 0 else np.nan,
            "loss": loss, "success": success, "message": message,
            "x0_alpha_sp": x0[0], "x0_alpha_ps": x0[1],
            "seconds": round(time.time() - t0, 1)}


# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="number of CPU processes (default: all cores)")
    parser.add_argument("--data", default=DATA_PATH, help="path to pa_sa_fit.csv")
    parser.add_argument("--loss", choices=["squared", "log"], default="squared",
                        help="squared = (data - model)^2; "
                             "log = (log(data + c) - log(model + c))^2 (default: squared)")
    parser.add_argument("--pseudocount", type=float, default=1e-5,
                        help="c added inside the logs for --loss log (default: 1e-5)")
    parser.add_argument("--out", default=None,
                        help="where to save the results table "
                             "(default: results/fits/fits_alphas_<loss>.csv)")
    args = parser.parse_args()
    if args.out is None:
        args.out = f"fits_alphas_{args.loss}.csv"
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

    n_workers = max(1, min(args.workers or 1, len(K_RATIOS)))   # no point using more than one per K ratio
    print(f"{n_subjects} subjects | fitting {len(K_RATIOS)} K ratios on {n_workers} processes "
          f"({os.cpu_count()} cores available)")

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                             initargs=(args.data, args.loss, args.pseudocount)) as pool:
        futures = {pool.submit(fit_one_ratio, r): r for r in K_RATIOS}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(f"  K_ratio={row['K_ratio']:>6}: loss={row['loss']:.3f}  "
                  f"alpha_sp={row['alpha_sp']:.4g}  alpha_ps={row['alpha_ps']:.4g}  "
                  f"({row['seconds']}s)", flush=True)
            if str(row["message"]).startswith("ERROR"):
                print(f"      {row['message']}", flush=True)
            # Save after every finished ratio, so stopping early keeps what's done
            pd.DataFrame(rows).sort_values("K_ratio").to_csv(args.out, index=False)

    fits = pd.DataFrame(rows).sort_values("K_ratio").reset_index(drop=True)
    print("\n" + fits.drop(columns="message").to_string())
    fits.to_csv(args.out, index=False)
    print(f"\nSaved to {args.out}  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":      # required on Windows for multiprocessing
    main()
