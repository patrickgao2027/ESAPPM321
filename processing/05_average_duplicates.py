"""
Step 5: average samples from the same patient at the same age into one sample.
In: processed/clean/pa_sa_fit.csv   Out: processed/clean/pa_sa_fit_dupavg.csv (used for all results)

Usage (from the CF_Math folder):
    python processing/05_average_duplicates.py
Later scripts use the averaged table with:
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python <script>.py
"""

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "processed", "clean", "pa_sa_fit.csv")
OUT = os.path.join(ROOT, "processed", "clean", "pa_sa_fit_dupavg.csv")
KEY = ["dataset", "subject", "age_years"]   # samples sharing all three are the same timepoint
PRESENT = 0.01                              # abundance above this counts as "present" (same as step 4)


def main():
    """Group same-timepoint samples, average P and S, recompute presence/state, and save."""
    df = pd.read_csv(IN)
    # Why average: several samples at one visit (e.g. sputum A/B pairs, throat + sputum) are not
    # independent observations, and the model has no way to explain two different values at one age.
    first = df.groupby(KEY, as_index=False, sort=False).first()
    means = df.groupby(KEY, as_index=False, sort=False)[["P", "S"]].mean()
    out = first.drop(columns=["P", "S"]).merge(means, on=KEY)
    # Recompute presence and state from the averaged abundances.
    pa, sa = out.P > PRESENT, out.S > PRESENT
    out["state"] = np.select([pa & sa, pa, sa], ["both", "PA", "SA"], "none")
    out["pa_present"], out["sa_present"] = pa, sa
    # Same columns and order as the input table, sorted by patient and age.
    out = out[df.columns].sort_values(KEY).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    changed = (out.groupby("state").size() - df.groupby("state").size()).to_dict()
    print(f"{len(df)} samples -> {len(out)} ({len(df) - len(out)} same-timepoint samples merged)")
    print(f"change in samples per state: {changed}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
