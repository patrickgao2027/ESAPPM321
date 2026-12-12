"""
Table Z: mean PA share D = P/(S+P) per age band (<1, 1-18, 18-30, 30+), observed vs the model's
D* = P*/(S*+P*) at each sample's age, and with alphas = 0 (K only). Samples with S + P > 0.02.
Output: <RESULTS>/pa_share/band_pa_share.csv

Run on the averaged table (PowerShell):
    $env:CF_DATA="processed/clean/pa_sa_fit_dupavg.csv"; $env:CF_RESULTS="results/dupavg"
    python analysis/pa_share_by_band.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("model", "age_groups", "growth_rates"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fit_utils import RESULTS, load_data  # noqa: E402
from fit_linear_K_age import Kage, equilibrium  # noqa: E402

BANDS = [0, 1, 18, 30, np.inf]                 # band edges in years, [lo, hi)
BAND_LABELS = ["<1", "1-18", "18-30", "30+"]


def main():
    df = load_data()
    K = Kage()                                 # K_s(age), K_p(age)
    fit = json.load(open(os.path.join(RESULTS, "r_refit_coinfected", "params.json")))["full"]
    a_sp, a_ps = fit["alpha_sp"], fit["alpha_ps"]

    # Samples with SA or PA present and a non-negligible total.
    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)].copy()
    age = d.age_years.to_numpy()
    d["observed_D"] = d.P / (d.S + d.P)

    # Model share at each sample's age. E* is clipped at 0 in case it leaves the positive quadrant.
    s_star, p_star = equilibrium(age, a_sp, a_ps, K)
    s_star, p_star = np.maximum(s_star, 0), np.maximum(p_star, 0)
    d["option2"] = p_star / (s_star + p_star)

    # Same with no competition (alphas = 0): the equilibrium is just (K_s, K_p).
    d["K_only"] = K.Kp(age) / (K.Ks(age) + K.Kp(age))

    d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
    table = (d.groupby("band", observed=True)
              .agg(n=("observed_D", "size"), observed_D=("observed_D", "mean"),
                   option2=("option2", "mean"), K_only=("K_only", "mean"))
              .reset_index())

    out_dir = os.path.join(RESULTS, "pa_share")
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, "band_pa_share.csv"), index=False)
    print(f"alpha_sp = {a_sp:.4f}, alpha_ps = {a_ps:.4f}; {len(d)} samples\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved {out_dir}")


if __name__ == "__main__":
    main()
