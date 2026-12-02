"""
Step 5: average samples taken at the same timepoint (same dataset, subject and age) into one
sample. P and S are averaged; state is recomputed with the same rule (present = abundance > 0.01);
the other columns come from the first sample of the group, and n_same_timepoint keeps the count.

In: processed/clean/pa_sa_fit.csv   Out: processed/clean/pa_sa_fit_dupavg.csv (original untouched)

To run any fit on the averaged table into its own results tree (results/dupavg/):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python <script>.py

Usage (from the CF_Math folder):
    python processing/05_average_duplicates.py
"""

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, "processed", "clean", "pa_sa_fit.csv")
OUT = os.path.join(ROOT, "processed", "clean", "pa_sa_fit_dupavg.csv")
KEY = ["dataset", "subject", "age_years"]
PRESENT = 0.01


def main():
    df = pd.read_csv(IN)
    first = df.groupby(KEY, as_index=False, sort=False).first()
    means = df.groupby(KEY, as_index=False, sort=False)[["P", "S"]].mean()
    out = first.drop(columns=["P", "S"]).merge(means, on=KEY)
    pa, sa = out.P > PRESENT, out.S > PRESENT
    out["state"] = np.select([pa & sa, pa, sa], ["both", "PA", "SA"], "none")
    out["pa_present"], out["sa_present"] = pa, sa
    out = out[df.columns].sort_values(KEY).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    changed = (out.groupby("state").size() - df.groupby("state").size()).to_dict()
    print(f"{len(df)} samples -> {len(out)} ({len(df) - len(out)} same-timepoint samples merged)")
    print(f"change in samples per state: {changed}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
