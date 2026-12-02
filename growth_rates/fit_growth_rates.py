"""
Step 2 of the staged fit: growth rates r_s (SA) and r_p (PA).

Uses single-species stretches only: runs of >= 3 consecutive samples from one patient
where just one species is present (state == "PA" or "SA"). With the competitor at 0,
Lotka-Volterra reduces to one-species logistic growth. Each species gets ONE r shared
by all its stretches. Time is age in years, so r is per year.

    logistic (primary):     dN/dt = r N (1 - N/K)   K fixed from step 1; each stretch
                                                    starts from its first sample.
                                                    This is what Lotka-Volterra gives, and
                                                    its r is passed on to step 3.
    exponential (reference): N(t) = N0_j * exp(r t)  log-linear, own fitted intercept per
                                                    stretch, so it has one extra free
                                                    parameter per stretch.

Both are scored on squared error and log-squared error. Because the exponential gets
a fitted intercept per stretch, its error isn't a like-for-like comparison.

Outputs:
    results/growth_rates/growth_rates.csv    one row per species x model
    results/growth_rates/r_selected.json     the r_s, r_p used by step 3

Usage (from the CF_Math folder; run carrying_capacity/find_K.py first):
    python growth_rates/fit_growth_rates.py
    python growth_rates/fit_growth_rates.py --select exponential
    python growth_rates/fit_growth_rates.py --loss log
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

from fit_utils import (DATA_PATH, K_JSON, R_JSON, RESULTS, load_data,  # noqa: E402
                       read_json, residual_sum, single_species_stretches, write_json)

OUT_DIR = os.path.join(RESULTS, "growth_rates")
R_MIN, R_MAX = 1e-6, 50.0
LOG_C = 1e-5          # pseudocount for the log-scale score (data in stretches are all > 0)


# ---------------- Exponential (closed form) ----------------
def fit_exponential(stretches):
    """Shared slope r of log N vs t with a separate intercept per stretch (fixed effects)."""
    num = den = 0.0
    per_stretch = []
    for s in stretches:
        tc = s["t"] - s["t"].mean()
        yc = np.log(s["N"]) - np.log(s["N"]).mean()
        sxx = np.sum(tc ** 2)
        num += np.sum(tc * yc)
        den += sxx
        per_stretch.append(np.sum(tc * yc) / sxx)
    r = num / den
    return r, np.array(per_stretch)


def predict_exponential(r, s):
    a = np.log(s["N"]).mean() - r * s["t"].mean()     # this stretch's best intercept
    return np.exp(a + r * s["t"])


# ---------------- Logistic (closed form solution, r fitted) ----------------
def predict_logistic(r, K, s):
    t, N0 = s["t"] - s["t"][0], s["N"][0]
    return K / (1 + ((K - N0) / N0) * np.exp(-r * t))


def logistic_loss(r, K, stretches, loss):
    return sum(residual_sum(s["N"], predict_logistic(r, K, s), loss, LOG_C) for s in stretches)


def fit_logistic(K, stretches, loss):
    """Coarse grid over log(r), then a bounded refinement around the best grid point."""
    grid = np.linspace(np.log(R_MIN), np.log(R_MAX), 241)
    vals = [logistic_loss(np.exp(g), K, stretches, loss) for g in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(lambda g: logistic_loss(np.exp(g), K, stretches, loss),
                          bounds=(lo, hi), method="bounded")
    r = float(np.exp(res.x))
    at_bound = np.isclose(r, R_MIN, rtol=1e-3) or np.isclose(r, R_MAX, rtol=1e-3)
    return r, at_bound


# ---------------- Scoring ----------------
def score(stretches, predict):
    sq = sum(residual_sum(s["N"], predict(s), "squared") for s in stretches)
    lg = sum(residual_sum(s["N"], predict(s), "log", LOG_C) for s in stretches)
    return sq, lg


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--select", choices=["logistic", "exponential"], default="logistic",
                   help="which model's r is passed on to the alpha fit (default: logistic, "
                        "the Lotka-Volterra model; exponential is for reference)")
    p.add_argument("--loss", choices=["squared", "log"], default="squared",
                   help="loss the logistic r is fitted on (default: squared)")
    p.add_argument("--min-len", type=int, default=3,
                   help="minimum samples per single-species stretch (default: 3)")
    p.add_argument("--K-s", type=float, default=None, help="override K_s from step 1")
    p.add_argument("--K-p", type=float, default=None, help="override K_p from step 1")
    p.add_argument("--data", default=DATA_PATH, help="path to pa_sa_fit.csv")
    args = p.parse_args()

    if args.K_s is None or args.K_p is None:
        K = read_json(K_JSON, "carrying_capacity/find_K.py")
        K_s = args.K_s if args.K_s is not None else K["K_s"]
        K_p = args.K_p if args.K_p is not None else K["K_p"]
    else:
        K_s, K_p = args.K_s, args.K_p
    print(f"Using K_s = {K_s:.4f}, K_p = {K_p:.4f}  (logistic model only)\n")

    df = load_data(args.data)
    rows, chosen = [], {}
    for species, K, rname in (("PA", K_p, "r_p"), ("SA", K_s, "r_s")):
        stretches = [s for s in single_species_stretches(df, species, args.min_len)
                     if np.ptp(s["t"]) > 0]                 # need time spread for a slope
        if not stretches:
            raise SystemExit(f"No {species}-only stretches with >= {args.min_len} samples.")
        n_samples = sum(len(s["t"]) for s in stretches)
        n_patients = len({(s["dataset"], s["subject"]) for s in stretches})
        print(f"{species}: {len(stretches)} stretches, {n_samples} samples, {n_patients} patients")

        r_exp, slopes = fit_exponential(stretches)
        sq, lg = score(stretches, lambda s: predict_exponential(r_exp, s))
        rows.append({"species": species, "model": "exponential", "r_per_year": r_exp,
                     "K_used": np.nan, "sse_squared": sq, "sse_log": lg, "r_at_bound": False,
                     "n_stretches": len(stretches), "n_samples": n_samples, "n_patients": n_patients,
                     "stretch_slope_median": np.median(slopes),
                     "stretch_slope_q25": np.quantile(slopes, 0.25),
                     "stretch_slope_q75": np.quantile(slopes, 0.75),
                     "stretch_slope_frac_negative": float(np.mean(slopes < 0))})

        r_log, at_bound = fit_logistic(K, stretches, args.loss)
        sq, lg = score(stretches, lambda s: predict_logistic(r_log, K, s))
        rows.append({"species": species, "model": "logistic", "r_per_year": r_log,
                     "K_used": K, "sse_squared": sq, "sse_log": lg, "r_at_bound": at_bound,
                     "n_stretches": len(stretches), "n_samples": n_samples, "n_patients": n_patients})

        chosen[rname] = r_log if args.select == "logistic" else r_exp

    table = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    table.to_csv(os.path.join(OUT_DIR, "growth_rates.csv"), index=False)

    print("\nLogistic (primary, Lotka-Volterra) and exponential (reference):")
    print("sse = error summed over all stretch samples. The exponential fits one intercept per "
          "stretch, so its sse isn't like-for-like.")
    show = ["species", "model", "r_per_year", "K_used", "sse_squared", "sse_log", "r_at_bound"]
    print(table[show].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    ex = table[table.model == "exponential"].set_index("species")
    print("\nPer-stretch exponential slopes (sanity check):")
    for sp in ("PA", "SA"):
        print(f"  {sp}: median {ex.loc[sp, 'stretch_slope_median']:.4g}  "
              f"IQR [{ex.loc[sp, 'stretch_slope_q25']:.4g}, {ex.loc[sp, 'stretch_slope_q75']:.4g}]  "
              f"{ex.loc[sp, 'stretch_slope_frac_negative']:.0%} negative")
    if (table.model.eq("exponential") & (table.r_per_year < 0)).any():
        print("NOTE: a pooled exponential r is negative: on average the stretches shrink, "
              "which pure exponential growth can't describe.")
    if table.r_at_bound.any():
        print(f"NOTE: a logistic r hit its search limit ({R_MIN} or {R_MAX} per year).")

    selected = {"r_s": float(chosen["r_s"]), "r_p": float(chosen["r_p"]), "model": args.select,
                "logistic_loss": args.loss, "K_s": K_s, "K_p": K_p, "units": "per year"}
    write_json(R_JSON, selected)
    print(f"\nSelected ({args.select}):  r_s = {selected['r_s']:.4g}   r_p = {selected['r_p']:.4g}  per year")
    print(f"Saved {os.path.join(OUT_DIR, 'growth_rates.csv')}")
    print(f"Saved {R_JSON}")


if __name__ == "__main__":
    main()
