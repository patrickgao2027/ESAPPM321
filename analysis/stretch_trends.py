"""
Is there a trend inside the stretches, or do they look random?

Series analysed (same definitions as analysis/plot_stretches_by_age.py, age class of first sample):
    PA-only stretches (P), SA-only stretches (S), co-infected trajectories (S and P separately)

Per group (series x age class):
    tau test     Kendall tau of abundance vs time in each stretch: share going up, share with
                 a significant trend (p < 0.05; about 5% expected by chance), and a sign test
                 of "more stretches go up than down"
    persistence  correlation of each sample with the next one in the same stretch (lag-1).
                 Near 0 = each visit looks like a fresh draw; near 1 = values carry over.
    ICC          share of the variance that is between stretches (patients sit at different
                 levels) rather than within a stretch (visit-to-visit scatter)
    gap          median days between consecutive samples

Outputs (results/figures/stretches/):
    stretch_trends.csv          one row per group
    stretch_trends_per_stretch.csv
    stretch_trends.png

Usage (from the CF_Math folder):
    python analysis/stretch_trends.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "analysis"))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fit_utils import RESULTS, load_data  # noqa: E402
from plot_stretches_by_age import CLASSES, age_class, collect  # noqa: E402

OUT = os.path.join(RESULTS, "figures", "stretches")
COL = {"PA-only P": "#2a78d6", "SA-only S": "#eb6834", "co-inf S": "#eb6834", "co-inf P": "#2a78d6"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"


def series(rows):
    out = []
    for s in rows["PA"]:
        out.append(("PA-only P", s, s["N"]))
    for s in rows["SA"]:
        out.append(("SA-only S", s, s["N"]))
    for s in rows["both"]:
        out.append(("co-inf S", s, s["S"]))
        out.append(("co-inf P", s, s["P"]))
    return out


def main():
    df = load_data()
    per, pairs = [], []
    for kind, s, y in series(collect(df)):
        t = s["t"]
        cls = age_class(t[0])
        tau, p = stats.kendalltau(t, y) if np.ptp(y) > 0 else (0.0, 1.0)
        per.append({"series": kind, "age_class": cls, "dataset": s["dataset"], "subject": s["subject"],
                    "n": len(y), "tau": tau, "p": p, "mean": y.mean(), "sd": y.std(ddof=1),
                    "start": y[0], "end": y[-1]})
        for i in range(len(y) - 1):
            pairs.append({"series": kind, "age_class": cls, "cur": y[i], "nxt": y[i + 1],
                          "dev": y[i] - y.mean(), "gap_days": (t[i + 1] - t[i]) * 365.25,
                          "sid": f"{s['dataset']}|{s['subject']}|{t[0]}"})
    per, pairs = pd.DataFrame(per), pd.DataFrame(pairs)
    os.makedirs(OUT, exist_ok=True)
    per.to_csv(os.path.join(OUT, "stretch_trends_per_stretch.csv"), index=False)

    rows = []
    for (kind, cls), g in per.groupby(["series", "age_class"], sort=False):
        pr = pairs[(pairs.series == kind) & (pairs.age_class == cls)]
        up, down = int((g.tau > 0).sum()), int((g.tau < 0).sum())
        sign_p = stats.binomtest(up, up + down).pvalue if up + down else np.nan
        lag1 = stats.pearsonr(pr.cur, pr.nxt)[0] if len(pr) > 2 else np.nan
        # one-way ICC on all samples of these stretches
        within = (g.sd ** 2 * (g.n - 1)).sum() / (g.n - 1).sum()
        between = np.var(g["mean"], ddof=1) if len(g) > 1 else np.nan
        rows.append({"series": kind, "age_class": cls, "stretches": len(g), "samples": int(g.n.sum()),
                     "median_gap_days": pr.gap_days.median(),
                     "pct_up": 100 * up / len(g), "pct_sig_up": 100 * ((g.tau > 0) & (g.p < .05)).mean(),
                     "pct_sig_down": 100 * ((g.tau < 0) & (g.p < .05)).mean(),
                     "sign_test_p": sign_p, "median_tau": g.tau.median(),
                     "lag1_corr": lag1,
                     "ICC_between": between / (between + within) if np.isfinite(between) else np.nan,
                     "mean_level": g["mean"].mean(), "within_sd": np.sqrt(within)})
    tab = pd.DataFrame(rows)
    tab["age_class"] = pd.Categorical(tab.age_class, CLASSES, ordered=True)
    tab = tab.sort_values(["series", "age_class"])
    tab.to_csv(os.path.join(OUT, "stretch_trends.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    plot(per, pairs, os.path.join(OUT, "stretch_trends.png"))
    print(f"Saved to {OUT}")


def plot(per, pairs, path):
    kinds = ["PA-only P", "SA-only S", "co-inf S", "co-inf P"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2), facecolor=SURF)
    for ax in axes.flat:
        ax.set_facecolor(SURF)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    marks = {CLASSES[0]: "o", CLASSES[1]: "s", CLASSES[2]: "^"}
    shade = {CLASSES[0]: 0.35, CLASSES[1]: 0.6, CLASSES[2]: 1.0}
    for j, k in enumerate(kinds):
        g = per[per.series == k]
        # row 1: tau distribution
        ax = axes[0, j]
        bins = np.linspace(-1, 1, 17)
        data = [g[g.age_class == c].tau for c in CLASSES]
        ax.hist(data, bins=bins, stacked=True, color=[COL[k]] * 3, alpha=1, edgecolor="white",
                label=CLASSES)
        for patch_set, c in zip(ax.containers, CLASSES):
            for patch in patch_set:
                patch.set_alpha(shade[c])
        ax.axvline(0, color=INK2, lw=1)
        sig = (g.p < .05).mean()
        ax.set_title(f"{k}: trend within each stretch\n{(g.tau > 0).mean():.0%} go up, {sig:.0%} significant (p<0.05)",
                     loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Kendall tau (abundance vs time)", color=INK2)
        if j == 0:
            ax.set_ylabel("Stretches", color=INK2)
            ax.legend(frameon=False, fontsize=8, title="first-sample age", title_fontsize=8)
        # row 2: next vs current
        ax = axes[1, j]
        pr = pairs[pairs.series == k]
        for c in CLASSES:
            q = pr[pr.age_class == c]
            ax.scatter(q.cur, q.nxt, s=10, color=COL[k], alpha=0.25 + 0.3 * shade[c], marker=marks[c],
                       edgecolor="none", label=c)
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
        r = stats.pearsonr(pr.cur, pr.nxt)[0]
        ax.set_title(f"Next sample vs current (lag-1 r = {r:.2f})", loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Abundance now", color=INK2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        if j == 0:
            ax.set_ylabel("Abundance at next sample", color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=125, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main()
