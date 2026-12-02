"""
Sensitivity check: average same-timepoint samples (same dataset, subject, age) into one sample,
recompute state (present = abundance > 0.01), and refit all three model options from scratch.

    1  constant staged      K = median single-species peak, logistic r, one alpha pair
    2  linear K, constant   K(age) linear refitted on the new peaks, r refitted, one alpha pair
    3  linear K, split      same K and r as 2, pediatric / adult alpha pairs

Outputs (results/model_options/duplicates/):
    pa_sa_fit_dupavg.csv     the averaged table (the original is untouched)
    params_compare.csv       parameters, original vs averaged
    metrics_compare.csv      metrics (analysis/model_metrics.py definitions), original vs averaged

Usage (from the CF_Math folder):
    python analysis/duplicates_sensitivity.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
for sub in ("model", "age_groups", "analysis", "carrying_capacity", "growth_rates", "alphas"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fit_by_age_group as fag  # noqa: E402
import fit_linear_K_age as flk  # noqa: E402
from find_K_by_age import fit_linear, patient_peaks  # noqa: E402
from fit_utils import RESULTS, coexistence_point, coinfected_trajectories, load_data, simulate_lv  # noqa: E402
from model_metrics import metrics, noise_variance, scored, trajectories  # noqa: E402

OUT = os.path.join(RESULTS, "model_options", "duplicates")
KEY = ["dataset", "subject", "age_years"]


def average_duplicates(df):
    first = df.groupby(KEY, as_index=False, sort=False).first()
    means = df.groupby(KEY, as_index=False, sort=False)[["P", "S"]].mean()
    out = first.drop(columns=["P", "S"]).merge(means, on=KEY)
    pa, sa = out.P > 0.01, out.S > 0.01
    out["state"] = np.select([pa & sa, pa, sa], ["both", "PA", "SA"], "none")
    out["pa_present"], out["sa_present"] = pa, sa
    return out.sort_values(["dataset", "subject", "age_years"]).reset_index(drop=True)


def make_K(df):
    pts, _n, _b = patient_peaks(df, [1, 18, 30])
    K = object.__new__(flk.Kage)
    for sp, a, b in (("SA", "s0", "s1"), ("PA", "p0", "p1")):
        q = pts[pts.species == sp]
        b0, b1 = fit_linear(q.age_at_peak.to_numpy(), q.peak.to_numpy(), "squared")
        setattr(K, a, b0)
        setattr(K, b, b1)
    return K


def fit_options(df, nv, label):
    params, mets = [], []
    fag.R_SHARED = True
    rows = fag.fit_everything(df, 8, 0)
    K = make_K(df)
    rt = flk.fit_r(df, K).set_index("param")
    r = (float(rt.at["r_s", "r_linear_K"]), float(rt.at["r_p", "r_linear_K"]))
    for mode in ("coinfected", "full"):
        tr = trajectories(df, mode)
        o = rows[("all", mode)]
        th = (o["r_s"], o["r_p"], o["K_s"], o["K_p"], o["alpha_sp"], o["alpha_ps"])
        eq1 = coexistence_point(o["K_s"], o["K_p"], o["alpha_sp"], o["alpha_ps"])
        params.append({"data": label, "option": "1 constant staged", "mode": mode, "K_s": f"{o['K_s']:.3f}",
                       "K_p": f"{o['K_p']:.3f}", "r_s": o["r_s"], "r_p": o["r_p"], "alpha_sp": f"{o['alpha_sp']:.3f}",
                       "alpha_ps": f"{o['alpha_ps']:.3f}", "S*(0.5)": eq1[0], "P*(0.5)": eq1[1],
                       "S*(40)": eq1[0], "P*(40)": eq1[1]})
        mets.append({"data": label, "option": "1 constant staged", "mode": mode,
                     **metrics(scored(tr, lambda t, y0: simulate_lv(th, t, y0), lambda t: eq1), 2, nv)})
        ks, kp = f"{K.s0:.3f}{K.s1:+.4f}·age", f"{K.p0:.3f}{K.p1:+.4f}·age"
        a_sp, a_ps, _ok = flk.fit_alpha(coinfected_trajectories(df, mode, 3), r, K, 8, 0)
        e05, e40 = flk.equilibrium(np.array([0.5]), a_sp, a_ps, K), flk.equilibrium(np.array([40]), a_sp, a_ps, K)
        params.append({"data": label, "option": "2 linear K, constant alpha", "mode": mode, "K_s": ks, "K_p": kp,
                       "r_s": r[0], "r_p": r[1], "alpha_sp": f"{a_sp:.3f}", "alpha_ps": f"{a_ps:.3f}",
                       "S*(0.5)": e05[0][0], "P*(0.5)": e05[1][0], "S*(40)": e40[0][0], "P*(40)": e40[1][0]})
        mets.append({"data": label, "option": "2 linear K, constant alpha", "mode": mode, **metrics(
            scored(tr, lambda t, y0: flk.simulate(r[0], r[1], a_sp, a_ps, K, t, y0),
                   lambda t: flk.equilibrium(t, a_sp, a_ps, K)), 2, nv)})
        parts, al = [], {}
        for g, lo, hi in (("pediatric", 0, 18), ("adult", 18, np.inf)):
            dg = df[(df.age_years >= lo) & (df.age_years < hi)]
            a = flk.fit_alpha(coinfected_trajectories(dg, mode, 3), r, K, 8, 0)[:2]
            al[g] = a
            parts.append(scored(trajectories(dg, mode),
                                lambda t, y0, a=a: flk.simulate(r[0], r[1], a[0], a[1], K, t, y0),
                                lambda t, a=a: flk.equilibrium(t, a[0], a[1], K)))
        e05 = flk.equilibrium(np.array([0.5]), *al["pediatric"], K)
        e40 = flk.equilibrium(np.array([40]), *al["adult"], K)
        params.append({"data": label, "option": "3 linear K, split alpha", "mode": mode, "K_s": ks, "K_p": kp,
                       "r_s": r[0], "r_p": r[1],
                       "alpha_sp": f"ped {al['pediatric'][0]:.3f} / adult {al['adult'][0]:.3f}",
                       "alpha_ps": f"ped {al['pediatric'][1]:.3f} / adult {al['adult'][1]:.3f}",
                       "S*(0.5)": e05[0][0], "P*(0.5)": e05[1][0], "S*(40)": e40[0][0], "P*(40)": e40[1][0]})
        mets.append({"data": label, "option": "3 linear K, split alpha", "mode": mode,
                     **metrics(pd.concat(parts), 4, nv)})
        print(f"  {label} {mode} done")
    return params, mets


def main():
    df = load_data()
    nv, _ = noise_variance(df)
    avg = average_duplicates(df)
    os.makedirs(OUT, exist_ok=True)
    avg.to_csv(os.path.join(OUT, "pa_sa_fit_dupavg.csv"), index=False)
    print(f"{len(df)} samples -> {len(avg)} after averaging same-timepoint samples")
    p0, m0 = fit_options(df, nv, "original")
    p1, m1 = fit_options(avg, nv, "duplicates averaged")
    P = pd.DataFrame(p0 + p1).sort_values(["mode", "option", "data"], ascending=[True, True, False])
    M = pd.DataFrame(m0 + m1).sort_values(["mode", "option", "data"], ascending=[True, True, False])
    P.to_csv(os.path.join(OUT, "params_compare.csv"), index=False)
    M.to_csv(os.path.join(OUT, "metrics_compare.csv"), index=False)
    with pd.option_context("display.width", 260):
        print(P.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(M[["data", "option", "mode", "n_scored", "RMSE", "R2_mean", "R2_ageband", "AIC", "level_R2"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
