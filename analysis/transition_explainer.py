"""
Worked example for the SA -> PA transition metrics (same definitions as analysis/transition_metrics.py),
on the "either" sample set (every sample with PA or SA present, S + P > 0.02).

Saves to <RESULTS>/model_options/transition/explainer/:
    crossover_steps.png   A: each sample's P>S (0/1) vs age, binned share, logistic curve, crossover
                          B: crossover ages from the patient bootstrap
    spearman_patients.png one point per patient: mean age vs mean PA share
    confusion.png         option 1 and option 2: model's dominant species vs observed
    numbers.json          coefficients, crossover, CI, confusion counts, kappa by hand

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python analysis/transition_explainer.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "age_groups"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fit_utils import RESULTS, load_data  # noqa: E402
from fit_linear_K_age import Kage  # noqa: E402
from transition_metrics import crossover, logit_fit, model_curves  # noqa: E402

OUT = os.path.join(RESULTS, "model_options", "transition", "explainer")
INK, INK2, GRID, SURF = "#1d2420", "#52514e", "#e6e5e0", "#fcfcfb"
PA, SA, ACC = "#2a78d6", "#eb6834", "#1baf7a"


def style(ax):
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    rng = np.random.default_rng(0)
    df = load_data()
    df["pid"] = df.dataset + "|" + df.subject.astype(str)
    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)].copy()
    d["D"] = d.P / (d.S + d.P)
    d["Pdom"] = (d.P > d.S).astype(int)
    b0, b1 = logit_fit(d.age_years.to_numpy(), d.Pdom.to_numpy())
    xo = crossover(b0, b1)
    groups = {k: g for k, g in d.groupby("pid")}
    pids = np.array(list(groups))
    boots = []
    for _ in range(500):
        bd = pd.concat([groups[k] for k in rng.choice(pids, len(pids))])
        bb = logit_fit(bd.age_years.to_numpy(), bd.Pdom.to_numpy())
        boots.append(crossover(*bb))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # naive (sample-level) bootstrap for contrast
    naive = []
    for _ in range(500):
        idx = rng.integers(0, len(d), len(d))
        bb = logit_fit(d.age_years.to_numpy()[idx], d.Pdom.to_numpy()[idx])
        naive.append(crossover(*bb))
    nlo, nhi = np.percentile(naive, [2.5, 97.5])
    os.makedirs(OUT, exist_ok=True)

    # ---- crossover figure ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=SURF, gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    style(ax)
    jit = rng.uniform(-0.03, 0.03, len(d))
    ax.scatter(d.age_years, d.Pdom + jit, s=6, alpha=0.18, color=np.where(d.Pdom == 1, PA, SA), edgecolor="none")
    bins = [0, 1, 6, 12, 18, 22, 26, 30, 35, 40, 60]
    d["bin"] = pd.cut(d.age_years, bins, right=False)
    g = d.groupby("bin", observed=True).agg(age=("age_years", "median"), p=("Pdom", "mean"), n=("Pdom", "size"))
    ax.scatter(g.age, g.p, s=np.clip(g.n / 2, 20, 200), color=INK, zorder=3, label="share of samples with P > S, per age bin")
    ages = np.linspace(0, 55, 400)
    ax.plot(ages, 1 / (1 + np.exp(-(b0 + b1 * ages))), color=ACC, lw=2.4, label=f"logistic fit: logit p = {b0:.2f} + {b1:.3f}·age")
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.axvline(xo, color=ACC, lw=1.5, ls=":")
    ax.axvspan(lo, hi, color=ACC, alpha=0.12, label=f"95% CI {lo:.1f}–{hi:.1f} (patient bootstrap)")
    ax.annotate(f"crossover = −b0/b1 = {xo:.1f} y", (xo, 0.5), xytext=(xo + 4, 0.32), fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_xlabel("Age (years)", color=INK2)
    ax.set_ylabel("PA dominant?  (1 = P > S, 0 = S > P)", color=INK2)
    ax.set_ylim(-0.08, 1.08)
    ax.set_title("A  Fit P(PA dominant) against age, read off where it crosses 50%", loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=8.5, loc="lower right", bbox_to_anchor=(1, 0.06))
    ax = axes[1]
    style(ax)
    ax.hist(boots, bins=30, color=ACC, alpha=0.75, label="resampling patients (used)")
    ax.hist(naive, bins=30, color=INK2, alpha=0.45, label="resampling samples (too narrow)")
    ax.axvline(xo, color=INK, lw=1.5)
    ax.set_xlabel("Crossover age from one resample (years)", color=INK2)
    ax.set_ylabel("Resamples (of 500)", color=INK2)
    ax.set_title("B  How sure are we? 500 bootstrap refits", loc="left", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "crossover_steps.png"), dpi=140, facecolor=SURF)
    plt.close(fig)

    # ---- spearman ----
    pm = d.groupby("pid").agg(age=("age_years", "mean"), D=("D", "mean"), n=("D", "size"))
    rho, prho = stats.spearmanr(pm.age, pm.D)
    rho_s, _ = stats.spearmanr(d.age_years, d.D)
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURF)
    style(ax)
    ax.scatter(pm.age, pm.D, s=np.clip(pm.n * 3, 10, 120), color=PA, alpha=0.45, edgecolor="none")
    ax.set_xlabel("Patient's mean age (years)", color=INK2)
    ax.set_ylabel("Patient's mean PA share P/(S+P)", color=INK2)
    ax.set_title(f"One point per patient (n = {len(pm)}): Spearman ρ = {rho:.2f}, p = {prho:.1g}", loc="left",
                 fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "spearman_patients.png"), dpi=140, facecolor=SURF)
    plt.close(fig)

    # ---- confusion matrices ----
    K = Kage()
    lin = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    c = pd.read_csv(os.path.join(RESULTS, "age_groups", "r_shared", "params.csv"))
    curves = model_curves(K, lin, c)
    conf = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURF)
    for ax, opt in zip(axes, ["1 constant staged", "2 linear K, constant alpha"]):
        s, p = curves[opt]["full"](d.age_years.to_numpy())
        pred = (p > s).astype(int)
        obs = d.Pdom.to_numpy()
        m = np.array([[np.sum((obs == 1) & (pred == 1)), np.sum((obs == 1) & (pred == 0))],
                      [np.sum((obs == 0) & (pred == 1)), np.sum((obs == 0) & (pred == 0))]])
        n = m.sum()
        po = (m[0, 0] + m[1, 1]) / n
        pe = ((m[0, 0] + m[1, 0]) * (m[0, 0] + m[0, 1]) + (m[0, 1] + m[1, 1]) * (m[1, 0] + m[1, 1])) / n ** 2
        kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
        tpr, tnr = m[0, 0] / m[0].sum(), m[1, 1] / m[1].sum()
        conf[opt] = {"PA_obs_PA_pred": int(m[0, 0]), "PA_obs_SA_pred": int(m[0, 1]), "SA_obs_PA_pred": int(m[1, 0]),
                     "SA_obs_SA_pred": int(m[1, 1]), "n": int(n), "accuracy": po, "chance_agreement": pe,
                     "kappa": kappa, "hit_rate_PA": tpr, "hit_rate_SA": tnr, "balanced_accuracy": (tpr + tnr) / 2}
        ax.imshow(m, cmap="Greens", vmin=0, vmax=n)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}", ha="center", va="center", fontsize=14,
                        color="white" if m[i, j] > n * 0.45 else INK)
        ax.set_xticks([0, 1], ["model says PA", "model says SA"])
        ax.set_yticks([0, 1], ["observed PA > SA", "observed SA > PA"])
        ax.set_title(f"{opt}\naccuracy {po:.2f}, κ = {kappa:.2f}", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion.png"), dpi=140, facecolor=SURF)
    plt.close(fig)

    nums = {"n_samples": int(len(d)), "n_patients": int(len(pids)), "pct_P_dominant": float(d.Pdom.mean()),
            "b0": b0, "b1": b1, "odds_ratio_per_year": float(np.exp(b1)), "odds_ratio_per_10y": float(np.exp(10 * b1)),
            "crossover": xo, "ci_patient": [lo, hi], "ci_naive_samples": [nlo, nhi],
            "spearman_patient": rho, "spearman_patient_p": prho, "spearman_sample_level": rho_s,
            "n_patients_spearman": int(len(pm)), "confusion": conf}
    json.dump(nums, open(os.path.join(OUT, "numbers.json"), "w"), indent=2, default=float)
    print(json.dumps(nums, indent=2, default=float))


if __name__ == "__main__":
    main()
