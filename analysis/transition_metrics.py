"""
Metrics for the SA -> PA transition itself (not visit-by-visit prediction).

Dominance share D = P / (S + P), on samples where S + P > 0.02. Two sample sets:
    co-infected   state == "both" samples, compared with each option's "coinfected" parameters
    either        every sample with PA or SA present, compared with each option's "full" parameters

Data side
    crossover age     logistic regression of [P > S] on age; crossover = age where P(P > S) = 0.5.
                      95% interval from a patient bootstrap (resample patients, refit).
    trend             Spearman correlation of age with D using ONE point per patient
                      (patient mean age, patient mean D), so dense patients don't inflate it.
    band means        mean D per age band (<1, 1-18, 18-30, 30+)
Model side (D* = P* / (S* + P*) at each sample's age; S*, P* clipped at 0 where the
coexistence point leaves the positive quadrant)
    crossover age     age where S*(age) = P*(age)
    band agreement    weighted RMSE between observed band mean D and the model's mean D* per band;
                      Spearman between band order of observed and model D
    dominance accuracy  share of samples where the model's dominant species at that age (P* > S*)
                      matches the observed one (P > S); balanced accuracy; baseline = always
                      predict the overall majority species
    Cohen's kappa     agreement between model and observed dominant species, corrected for chance
    AUC               ROC area of the model's D* as a score for "P > S" (threshold-free; 0.5 = no
                      information). Data reference: AUC of the age-only logistic regression = the
                      best any monotone function of age can do.

Outputs (results/model_options/transition/):
    transition_metrics.csv, transition_bands.csv, transition.png

Usage (from the CF_Math folder):
    python analysis/transition_metrics.py
    python analysis/transition_metrics.py --boot 1000
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "age_groups"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from sklearn.metrics import cohen_kappa_score, roc_auc_score  # noqa: E402

from fit_utils import RESULTS, coexistence_point, load_data  # noqa: E402
from fit_linear_K_age import Kage, equilibrium  # noqa: E402

OUT = os.path.join(RESULTS, "model_options", "transition")
BANDS = [0, 1, 18, 30, np.inf]
BAND_LABELS = ["<1", "1-18", "18-30", "30+"]
OPT_C = {"1 constant staged": "#7a7973", "2 linear K, constant alpha": "#1baf7a", "3 linear K, split alpha": "#8a5cd1"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"


def logit_fit(age, y):
    a = (age - 20) / 20                          # scaled for a stable fit

    def nll(b):
        z = b[0] + b[1] * a
        return np.sum(np.logaddexp(0, z) - y * z)
    b = minimize(nll, [0, 0], method="BFGS").x
    b0, b1 = b[0] - b[1] * 1.0, b[1] / 20        # back to raw age: z = b0 + b1*age
    return b0, b1


def crossover(b0, b1):
    return -b0 / b1 if b1 != 0 else np.nan


def model_curves(K, lin, c):
    """Return {option: {mode: function(age) -> (S*, P*)}} and crossover ages."""
    f = {}
    for mode in ("coinfected", "full"):
        o = c[(c.group == "all") & (c["mode"] == mode)].iloc[0]
        s1, p1 = coexistence_point(o.K_s, o.K_p, o.alpha_sp, o.alpha_ps)
        f.setdefault("1 constant staged", {})[mode] = lambda a, s1=s1, p1=p1: (np.full_like(a, s1, float),
                                                                               np.full_like(a, p1, float))
        al = lin["alphas"][f"constant_all_{mode}"]
        f.setdefault("2 linear K, constant alpha", {})[mode] = \
            lambda a, al=al: tuple(np.maximum(v, 0) for v in equilibrium(a, al["alpha_sp"], al["alpha_ps"], K))
        ped, adu = lin["alphas"][f"split_pediatric_{mode}"], lin["alphas"][f"split_adult_{mode}"]

        def split(a, ped=ped, adu=adu):
            a = np.asarray(a, float)
            sp, pp = equilibrium(a, ped["alpha_sp"], ped["alpha_ps"], K)
            sa, pa = equilibrium(a, adu["alpha_sp"], adu["alpha_ps"], K)
            return np.maximum(np.where(a < 18, sp, sa), 0), np.maximum(np.where(a < 18, pp, pa), 0)
        f.setdefault("3 linear K, split alpha", {})[mode] = split
    return f


def model_crossover(fn):
    ages = np.linspace(0.01, 60, 60001)
    s, p = fn(ages)
    d = p - s
    idx = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if len(idx) == 0:
        return "none (P* > S* at all ages)" if d[0] > 0 else "none (S* > P* at all ages)"
    return ", ".join(f"{ages[i]:.1f}" for i in idx)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boot", type=int, default=500)
    args = p.parse_args()
    rng = np.random.default_rng(0)

    df = load_data()
    df["pid"] = df.dataset + "|" + df.subject.astype(str)
    K = Kage()
    lin = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    c = pd.read_csv(os.path.join(RESULTS, "age_groups", "r_shared", "params.csv"))
    curves = model_curves(K, lin, c)
    sets = {"co-infected": ("coinfected", df[df.state == "both"]),
            "either": ("full", df[(df.state.isin(["PA", "SA", "both"])) & (df.S + df.P > 0.02)])}

    met, bands_out = [], []
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=SURF, sharey=True)
    for ax, (name, (mode, d)) in zip(axes, sets.items()):
        d = d[d.S + d.P > 0.02].copy()
        d["D"] = d.P / (d.S + d.P)
        d["Pdom"] = (d.P > d.S).astype(int)
        d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
        b0, b1 = logit_fit(d.age_years.to_numpy(), d.Pdom.to_numpy())
        xo = crossover(b0, b1)
        pids = d.pid.unique()
        groups = {k: g for k, g in d.groupby("pid")}
        boots = []
        for _ in range(args.boot):
            bd = pd.concat([groups[k] for k in rng.choice(pids, len(pids))])
            bb = logit_fit(bd.age_years.to_numpy(), bd.Pdom.to_numpy())
            boots.append(crossover(*bb) if bb[1] > 0 else np.nan)
        boots = np.array(boots)
        pm = d.groupby("pid").agg(age=("age_years", "mean"), D=("D", "mean"), n=("D", "size"))
        rho, prho = stats.spearmanr(pm.age, pm.D)
        bt = d.groupby("band", observed=True).agg(n=("D", "size"), patients=("pid", "nunique"), D_obs=("D", "mean"),
                                                  pct_P_dominant=("Pdom", "mean"))
        bt["pct_P_dominant"] *= 100
        maj = int(d.Pdom.mean() >= 0.5)
        base_acc = (d.Pdom == maj).mean()
        met.append({"sample_set": name, "source": "data", "n_samples": len(d), "n_patients": len(pids),
                    "crossover_age": f"{xo:.1f}", "crossover_95CI": f"{np.nanpercentile(boots, 2.5):.1f}-{np.nanpercentile(boots, 97.5):.1f}",
                    "boot_no_crossover_pct": 100 * np.isnan(boots).mean(),
                    "trend_spearman_patient_level": rho, "trend_p": prho,
                    "accuracy": np.nan, "balanced_accuracy": np.nan,
                    "cohen_kappa": np.nan, "AUC": roc_auc_score(d.Pdom, d.age_years),
                    "baseline_accuracy_majority": base_acc})
        # data plot
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.scatter(pm.age, pm.D, s=np.clip(pm.n * 4, 8, 90), color="#b4b2ab", alpha=0.5, edgecolor="none",
                   label="patient mean D (size = samples)")
        bmid = d.groupby("band", observed=True).age_years.median()
        ax.plot(bmid, bt.D_obs, "s", color="#111", ms=8, label="observed band mean D")
        ages = np.linspace(0.05, 55, 500)
        ax.plot(ages, 1 / (1 + np.exp(-(b0 + b1 * ages))), color="#111", lw=1.5, ls="--",
                label=f"data: P(P > S) logistic, crossover {xo:.1f} y")
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        ax.axvspan(lo, hi, color="#111", alpha=0.07, label=f"data crossover 95% CI {lo:.1f}-{hi:.1f}")
        for opt, fns in curves.items():
            fn = fns[mode]
            s, pp = fn(d.age_years.to_numpy())
            Dm = pp / np.clip(s + pp, 1e-9, None)
            pred = (pp > s).astype(int)
            acc = (pred == d.Pdom).mean()
            tpr = (pred[d.Pdom == 1] == 1).mean()
            tnr = (pred[d.Pdom == 0] == 0).mean()
            bm = pd.Series(Dm, index=d.index).groupby(d.band, observed=True).mean()
            w = bt.n / bt.n.sum()
            rmse = np.sqrt(np.sum(w * (bt.D_obs - bm) ** 2))
            bands_out.append(pd.DataFrame({"sample_set": name, "option": opt, "band": bt.index.astype(str),
                                           "n": bt.n.values, "D_obs": bt.D_obs.values, "D_model": bm.values,
                                           "pct_P_dominant_obs": bt.pct_P_dominant.values}))
            met.append({"sample_set": name, "source": opt, "n_samples": len(d), "n_patients": len(pids),
                        "crossover_age": model_crossover(fn), "crossover_95CI": "",
                        "boot_no_crossover_pct": np.nan,
                        "trend_spearman_patient_level": stats.spearmanr(bt.D_obs, bm)[0] if bm.nunique() > 1 else np.nan,
                        "trend_p": np.nan, "band_RMSE_D": rmse, "accuracy": acc,
                        "balanced_accuracy": 0.5 * (tpr + tnr),
                        "cohen_kappa": cohen_kappa_score(d.Pdom, pred),
                        "AUC": roc_auc_score(d.Pdom, Dm) if np.ptp(Dm) > 0 else 0.5,
                        "baseline_accuracy_majority": base_acc})
            s, pp = fn(ages)
            ax.plot(ages, pp / (s + pp), color=OPT_C[opt], lw=2.2, label=f"model D*: {opt}")
        ax.axhline(0.5, color=INK2, lw=0.8)
        ax.set_title(f"PA share D = P/(S+P), {name} samples\n(model: {mode}-mode parameters)", loc="left",
                     fontweight="bold", fontsize=10)
        ax.set_xlabel("Age (years)", color=INK2)
        ax.set_ylim(-0.02, 1.02)
        for x in (1, 18, 30):
            ax.axvline(x, color=GRID, lw=1, ls=":")
    axes[0].set_ylabel("P / (S + P)", color=INK2)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "transition.png"), dpi=135, facecolor=SURF)
    m = pd.DataFrame(met)
    m.to_csv(os.path.join(OUT, "transition_metrics.csv"), index=False)
    bo = pd.concat(bands_out)
    bo.to_csv(os.path.join(OUT, "transition_bands.csv"), index=False)
    with pd.option_context("display.width", 260):
        print(m.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(bo.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
