"""
Look for cycles in the daily-sampled adult dataset (PRJEB36034) with a Lomb-Scargle periodogram.

Lomb-Scargle fits a sine wave at each trial period directly to the (unevenly spaced) sample
times; "power" = share of the variance that sine explains. A real cycle = one clear peak.

Significance: shuffle each patient's values across its own sample times (destroys any rhythm,
keeps the values and the sampling pattern), recompute the periodogram, keep the highest peak.
Repeat N times. p = share of shuffles whose highest peak beats the observed highest peak.
The 95th percentile of the shuffled maxima is drawn as the "chance" line.

Trial periods: from 2 x median sampling gap up to half the patient's follow-up.
Patients included: >= 30 samples and the series is not constant (P, and S where present).

Outputs (results/figures/periodogram/):
    periodogram_daily.png          periodogram per patient with the chance line
    timeseries_daily.png           P over time per patient, coloured by clinical state
    periodogram_daily.csv          best period, power, p-value per patient x species

Usage (from the CF_Math folder):
    python analysis/periodogram_daily.py
    python analysis/periodogram_daily.py --shuffles 2000
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.timeseries import LombScargle  # noqa: E402

from fit_utils import RESULTS, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "figures", "periodogram")
DATASET = "PRJEB36034"
COL = {"P": "#2a78d6", "S": "#eb6834"}
STATE_C = {"stable": "#1baf7a", "exacerbation": "#d03b3b", "treatment": "#8a5cd1"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"


def periodogram(t, y, periods):
    return LombScargle(t, y).power(1 / periods)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shuffles", type=int, default=1000)
    p.add_argument("--min-samples", type=int, default=30)
    args = p.parse_args()
    rng = np.random.default_rng(0)

    df = load_data()
    d = df[df.dataset == DATASET].copy()
    d["t_days"] = (d.age_years - d.groupby("subject").age_years.transform("min")) * 365.25
    rows, curves = [], []
    for subj, g in d.groupby("subject"):
        t = g.t_days.to_numpy()
        for sp in ("P", "S"):
            y = g[sp].to_numpy()
            if len(y) < args.min_samples or np.ptp(y) < 0.01 or (y > 0.01).mean() < 0.2:
                continue
            gap = np.median(np.diff(t))
            periods = np.geomspace(max(2 * gap, 2.0), np.ptp(t) / 2, 400)
            pw = periodogram(t, y, periods)
            null_max = np.array([periodogram(t, rng.permutation(y), periods).max() for _ in range(args.shuffles)])
            i = int(np.argmax(pw))
            pval = (1 + np.sum(null_max >= pw[i])) / (1 + args.shuffles)
            rows.append({"subject": subj, "species": sp, "n_samples": len(y), "span_days": np.ptp(t),
                         "median_gap_days": gap, "best_period_days": periods[i], "peak_power": pw[i],
                         "chance95_power": np.quantile(null_max, 0.95), "p_value": pval,
                         "mean": y.mean(), "sd": y.std(ddof=1)})
            curves.append((subj, sp, periods, pw, np.quantile(null_max, 0.95), pval))
            print(f"{subj} {sp}: n={len(y)}, best period {periods[i]:.1f} d, power {pw[i]:.3f}, "
                  f"chance95 {np.quantile(null_max, .95):.3f}, p = {pval:.3f}")
    tab = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    tab.to_csv(os.path.join(OUT, "periodogram_daily.csv"), index=False)

    # periodograms
    n = len(curves)
    cols = 3
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(15, 3.6 * np.ceil(n / cols)),
                             facecolor=SURF, squeeze=False)
    for ax, (subj, sp, per, pw, c95, pval) in zip(axes.flat, curves):
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.plot(per, pw, color=COL[sp], lw=1.4)
        ax.axhline(c95, color=INK2, ls="--", lw=1, label="95% of shuffled max")
        ax.set_xscale("log")
        ax.set_ylim(0, max(pw.max(), c95) * 1.15)
        i = int(np.argmax(pw))
        ax.annotate(f"{per[i]:.0f} d", (per[i], pw[i]), textcoords="offset points", xytext=(4, 4),
                    fontsize=8, color=INK2)
        ax.set_title(f"{subj}, {sp}: best {per[i]:.0f} days, p = {pval:.2f}", loc="left", fontsize=10,
                     fontweight="bold")
        ax.set_xlabel("Period (days)", color=INK2)
        ax.set_ylabel("Power", color=INK2)
        ax.legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "periodogram_daily.png"), dpi=125, facecolor=SURF)
    plt.close(fig)

    # time series
    subs = sorted(d.subject.unique())
    fig, axes = plt.subplots(len(subs), 1, figsize=(14, 2.1 * len(subs)), facecolor=SURF, sharey=True)
    for ax, subj in zip(axes, subs):
        g = d[d.subject == subj]
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.plot(g.t_days, g.P, color=COL["P"], lw=0.8, alpha=0.6)
        ax.plot(g.t_days, g.S, color=COL["S"], lw=0.8, alpha=0.6)
        for st, c in STATE_C.items():
            q = g[g.clinical_state == st]
            ax.scatter(q.t_days, q.P, s=12, color=c, zorder=3, label=st)
        ax.set_title(f"{subj} (age {g.age_years.min():.0f}), {len(g)} samples", loc="left", fontsize=10,
                     fontweight="bold")
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("Rel. abundance", color=INK2)
    axes[0].plot([], [], color=COL["P"], label="P (line)")
    axes[0].plot([], [], color=COL["S"], label="S (line)")
    axes[0].legend(frameon=False, fontsize=8, ncol=5, loc="upper right")
    axes[-1].set_xlabel("Days since first sample", color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "timeseries_daily.png"), dpi=115, facecolor=SURF)
    plt.close(fig)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
