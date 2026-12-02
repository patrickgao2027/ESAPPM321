"""
Alternative goodness-of-fit metrics for the three model options (same scored samples as R^2:
every sample after a trajectory's first).

    RMSE, MAE              error in relative-abundance units
    R2_mean                1 - SSE / SS around the grand mean          (the R^2 used so far)
    R2_ageband             1 - SSE / SS around age-band means          (fair baseline for an age model:
                           bands <1, 1-18, 18-30, 30+, means taken from the same samples)
    R2_patient_weighted    R2_mean with each patient weighted equally  (stops dense patients dominating)
    AIC                    n ln(SSE/n) + 2k, k = parameters fitted to these trajectories (alphas)
    level_R2               do the model's equilibria match the observed AGE-BAND MEANS?
                           1 - sum_b n_b[(Sbar_b - S*_b)^2 + (Pbar_b - P*_b)^2] /
                               sum_b n_b[(Sbar_b - Sbar)^2 + (Pbar_b - Pbar)^2]
                           (S*_b = mean equilibrium over the band's samples)
    noise ceiling          share of variance left after removing replicate noise, estimated from
                           same-day duplicate samples in PRJEB36034 (sigma^2 = mean(diff^2)/2)

Outputs: results/model_options/metrics.csv

Usage (from the CF_Math folder):
    python analysis/model_metrics.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "age_groups"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fit_utils import ORIGINAL_DATA_PATH, RESULTS, SUBJECT_KEY, coexistence_point, load_data, simulate_lv  # noqa: E402
from fit_linear_K_age import Kage, equilibrium, simulate  # noqa: E402

OUT = os.path.join(RESULTS, "model_options")
BANDS = [0, 1, 18, 30, np.inf]


def trajectories(df, mode, min_samples=3):
    out = []
    for key, g in df.groupby(SUBJECT_KEY, sort=False):
        both = (g.state == "both").to_numpy()
        if not both.any():
            continue
        g = g[both] if mode == "coinfected" else g.iloc[int(np.argmax(both)):]
        if len(g) >= min_samples:
            out.append((key, g.age_years.to_numpy(), g.S.to_numpy(), g.P.to_numpy()))
    return out


def scored(trajs, predict, eq):
    rows = []
    for key, t, S, P in trajs:
        y = predict(t, [S[0], P[0]])
        s_eq, p_eq = eq(t)
        for i in range(1, len(t)):
            rows.append({"pid": f"{key[0]}|{key[1]}", "age": t[i], "S": S[i], "P": P[i], "Sh": y[0][i],
                         "Ph": y[1][i], "Se": float(np.broadcast_to(s_eq, t.shape)[i]),
                         "Pe": float(np.broadcast_to(p_eq, t.shape)[i])})
    return pd.DataFrame(rows)


def metrics(d, k, noise_var):
    n = len(d)
    err2 = (d.S - d.Sh) ** 2 + (d.P - d.Ph) ** 2
    sse = err2.sum()
    ss_mean = ((d.S - d.S.mean()) ** 2 + (d.P - d.P.mean()) ** 2).sum()
    d = d.assign(band=pd.cut(d.age, BANDS, right=False))
    bm = d.groupby("band", observed=True)[["S", "P", "Se", "Pe"]].transform("mean")
    ss_band = ((d.S - bm.S) ** 2 + (d.P - bm.P) ** 2).sum()
    w = 1 / d.groupby("pid").pid.transform("size")
    Sw, Pw = np.average(d.S, weights=w), np.average(d.P, weights=w)
    r2w = 1 - (w * err2).sum() / (w * ((d.S - Sw) ** 2 + (d.P - Pw) ** 2)).sum()
    b = d.groupby("band", observed=True).agg(n=("S", "size"), S=("S", "mean"), P=("P", "mean"),
                                             Se=("Se", "mean"), Pe=("Pe", "mean"))
    lvl = 1 - (b.n * ((b.S - b.Se) ** 2 + (b.P - b.Pe) ** 2)).sum() / \
        (b.n * ((b.S - d.S.mean()) ** 2 + (b.P - d.P.mean()) ** 2)).sum()
    return {"n_scored": n, "n_patients": d.pid.nunique(), "k_fitted": k, "SSE": sse,
            "RMSE": np.sqrt(sse / (2 * n)), "MAE": np.mean(np.abs(np.r_[d.S - d.Sh, d.P - d.Ph])),
            "R2_mean": 1 - sse / ss_mean, "R2_ageband": 1 - sse / ss_band,
            "R2_patient_weighted": r2w, "AIC": n * np.log(sse / n) + 2 * k, "level_R2": lvl,
            "ageband_baseline_R2": 1 - ss_band / ss_mean,
            "noise_ceiling_R2": 1 - 2 * n * noise_var / ss_mean}


def noise_variance(_df=None):
    """Always estimated on the ORIGINAL table: the averaged table has no same-day duplicates left."""
    diffs = []
    d = load_data(ORIGINAL_DATA_PATH)
    d = d[d.dataset == "PRJEB36034"]
    for _k, g in d.groupby(["subject", "age_years"]):
        if len(g) > 1:
            for sp in ("S", "P"):
                x = g[sp].to_numpy()
                diffs.extend((x[1:] - x[0]) ** 2)
    return 0.5 * np.mean(diffs), len(diffs) // 2


def main():
    df = load_data()
    K = Kage()
    nv, npairs = noise_variance(df)
    print(f"replicate noise variance per value = {nv:.4f} (SD {np.sqrt(nv):.3f}) from {npairs} same-day pairs")
    c = pd.read_csv(os.path.join(RESULTS, "age_groups", "r_shared", "params.csv"))
    lin = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    rs, rp = lin["r_s"], lin["r_p"]
    rows = []
    for mode in ("coinfected", "full"):
        tr = trajectories(df, mode)
        # option 1
        o = c[(c.group == "all") & (c["mode"] == mode)].iloc[0]
        th = (o.r_s, o.r_p, o.K_s, o.K_p, o.alpha_sp, o.alpha_ps)
        s1 = coexistence_point(o.K_s, o.K_p, o.alpha_sp, o.alpha_ps)
        d1 = scored(tr, lambda t, y0: simulate_lv(th, t, y0), lambda t: s1)
        rows.append({"option": "1 constant staged", "mode": mode, **metrics(d1, 2, nv)})
        # option 2
        a = lin["alphas"][f"constant_all_{mode}"]
        d2 = scored(tr, lambda t, y0: simulate(rs, rp, a["alpha_sp"], a["alpha_ps"], K, t, y0),
                    lambda t: equilibrium(t, a["alpha_sp"], a["alpha_ps"], K))
        rows.append({"option": "2 linear K, constant alpha", "mode": mode, **metrics(d2, 2, nv)})
        # option 3 (trajectories split at 18)
        parts = []
        for g, lo, hi in (("pediatric", 0, 18), ("adult", 18, np.inf)):
            a = lin["alphas"][f"split_{g}_{mode}"]
            tg = trajectories(df[(df.age_years >= lo) & (df.age_years < hi)], mode)
            parts.append(scored(tg, lambda t, y0, a=a: simulate(rs, rp, a["alpha_sp"], a["alpha_ps"], K, t, y0),
                                lambda t, a=a: equilibrium(t, a["alpha_sp"], a["alpha_ps"], K)))
        rows.append({"option": "3 linear K, split alpha", "mode": mode, **metrics(pd.concat(parts), 4, nv)})
    tab = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    tab.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
