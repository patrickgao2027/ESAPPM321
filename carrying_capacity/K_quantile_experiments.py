"""
Experiment: carrying capacity K = a higher quantile (p90) of the per-patient single-species
peaks instead of the median, run through the same staged pipeline (K -> r -> alpha).

For each quantile q (default 0.5 = current method, 0.75, 0.9):
    K      q-quantile of each patient's peak in single-species samples, per age group
    r      one logistic r per species (shared across pediatric / adult), K fixed
    alpha  SLSQP multi-start, r and K fixed, same constraints as always
Groups: all (constant parameters = the original staged fit), pediatric (<18), adult (>=18).
Uses the functions in age_groups/fit_by_age_group.py unchanged; only the K summary differs.
No CV, no bootstrap.

Also writes K per 4 age classes (<1, 1-18, 18-30, 30+) as median and p90.

Outputs (results/carrying_capacity/quantile_experiments/):
    params_q<q>.csv        one row per group x mode (same columns as age_groups params.csv)
    params_all_q.csv       all quantiles stacked
    K_by_age_quantiles.csv K per age class: median and p90
    params_q<q>.json       parameters for the fixed-point step

Usage (from the CF_Math folder):
    python carrying_capacity/K_quantile_experiments.py
    python carrying_capacity/K_quantile_experiments.py --quantiles 0.9
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "age_groups"))
sys.path.insert(0, os.path.join(ROOT, "model"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fit_by_age_group as fag  # noqa: E402
from fit_utils import DATA_PATH, RESULTS, load_data, write_json  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "carrying_capacity", "quantile_experiments")


def make_fit_K(q):
    def fit_K(df):
        out = {}
        for sp, col, name in (("PA", "P", "K_p"), ("SA", "S", "K_s")):
            peaks = df[df.state == sp].groupby(["dataset", "subject"])[col].max()
            out[name] = float(peaks.quantile(q)) if len(peaks) else np.nan
            out[f"n_{name}"] = int(len(peaks))
        return out
    return fit_K


def K_by_age(df, edges=(1, 18, 30)):
    bounds = [0, *edges, np.inf]
    labels = ["<1", "1-18", "18-30", "30+"]
    rows = []
    for sp, col in (("PA", "P"), ("SA", "S")):
        for lab, lo, hi in zip(labels, bounds[:-1], bounds[1:]):
            d = df[(df.age_years >= lo) & (df.age_years < hi) & (df.state == sp)]
            peaks = d.groupby(["dataset", "subject"])[col].max()
            rows.append({"species": sp, "age_class": lab, "n_patients": len(peaks),
                         "K_median": peaks.median(), "K_p75": peaks.quantile(.75),
                         "K_p90": peaks.quantile(.9)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quantiles", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--data", default=DATA_PATH)
    args = p.parse_args()

    df = load_data(args.data)
    os.makedirs(OUT_DIR, exist_ok=True)
    kba = K_by_age(df)
    kba.to_csv(os.path.join(OUT_DIR, "K_by_age_quantiles.csv"), index=False)
    print(kba.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fag.R_SHARED = True
    allrows = []
    for q in args.quantiles:
        t0 = time.time()
        fag.fit_K = make_fit_K(q)
        rows = fag.fit_everything(df, args.starts, 0)
        tab = pd.DataFrame(rows.values())
        tab.insert(0, "K_quantile", q)
        tag = f"q{int(round(q * 100))}"
        tab.to_csv(os.path.join(OUT_DIR, f"params_{tag}.csv"), index=False)
        write_json(os.path.join(OUT_DIR, f"params_{tag}.json"),
                   {f"{r['group']}_{r['mode']}": {k: r[k] for k in ("r_s", "r_p", "K_s", "K_p", "alpha_sp", "alpha_ps")}
                    for r in rows.values()})
        allrows.append(tab)
        show = ["group", "mode", "K_s", "K_p", "r_s", "r_p", "alpha_sp", "alpha_ps", "S_star", "P_star",
                "R2", "R2_vs_eq", "R2_persist"]
        print(f"\nK = q{q:g} of patient peaks  ({time.time() - t0:.0f}s)")
        print(tab[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    pd.concat(allrows).to_csv(os.path.join(OUT_DIR, "params_all_q.csv"), index=False)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
