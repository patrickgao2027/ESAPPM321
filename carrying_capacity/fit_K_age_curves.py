"""
Carrying capacity as a smooth function of age:
    SA:  K_s(age) = A * exp(-b * age)                 negative exponential (b > 0)
    PA:  K_p(age) = A * exp(b * age)                  exponential

Data points: the same per-patient peaks as carrying_capacity/find_K_by_age.py
(each patient's peak in single-species samples within each age class, at the age of the peak),
read from results/carrying_capacity/K_by_age_points.csv.

Each curve is fitted two ways:
    ls    least squares on the peaks               (a mean trend, like the linear fit)
    q90   90th-percentile (quantile/pinball) loss  (an upper-envelope trend, matching K = p90)
The linear fit K = b0 + b1*age is refitted the same two ways for comparison.

Outputs (results/carrying_capacity/K_age_curves/):
    K_age_curves.csv     parameters, SSE, AIC (ls only), K at ages 0.5, 10, 25, 40
    K_age_curves.png     peaks with all curves, plus class medians and p90s
    K_age_curves.json

Usage (from the CF_Math folder; run carrying_capacity/find_K_by_age.py first):
    python carrying_capacity/fit_K_age_curves.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from fit_utils import RESULTS, write_json  # noqa: E402

PTS = os.path.join(RESULTS, "carrying_capacity", "K_by_age_points.csv")
OUT_DIR = os.path.join(RESULTS, "carrying_capacity", "K_age_curves")
TAU = 0.9
AGES = [0.5, 10, 25, 40]


def logistic_dec(a, p):
    L, k, a0 = p
    return L / (1 + np.exp(np.clip(k * (a - a0), -50, 50)))


def neg_expo(a, p):
    A, b = p
    return A * np.exp(-b * a)


def expo(a, p):
    A, b = p
    return A * np.exp(np.clip(b * a, -50, 50))


def linear(a, p):
    return p[0] + p[1] * a


MODELS = {
    "SA": {"neg_exponential": (neg_expo, ["A", "b"], [[0.5, 0.01], [0.9, 0.05], [0.3, 0.001]], [(1e-4, 2.0), (0, 2)]),
           "linear": (linear, ["b0", "b1"], [[0.5, -0.005]], [(-2, 2), (-1, 1)])},
    "PA": {"exponential": (expo, ["A", "b"], [[0.3, 0.02], [0.1, 0.1], [0.5, 0.005]], [(1e-4, 2.0), (-1, 1)]),
           "linear": (linear, ["b0", "b1"], [[0.3, 0.01]], [(-2, 2), (-1, 1)])},
}


def loss_fn(kind, f, a, y):
    if kind == "ls":
        return lambda p: np.sum((y - f(a, p)) ** 2)
    def pinball(p):
        u = y - f(a, p)
        return np.sum(np.maximum(TAU * u, (TAU - 1) * u))
    return pinball


def fit(kind, f, starts, bounds, a, y):
    best = None
    obj = loss_fn(kind, f, a, y)
    for s in starts:
        for method in ("L-BFGS-B", "Powell"):
            r = minimize(obj, s, method=method, bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
    return best.x, float(best.fun)


def main():
    pts = pd.read_csv(PTS)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, curves = [], {}
    for sp, models in MODELS.items():
        q = pts[pts.species == sp]
        a, y = q.age_at_peak.to_numpy(), q.peak.to_numpy()
        n = len(y)
        for name, (f, pnames, starts, bounds) in models.items():
            for kind in ("ls", "q90"):
                p, val = fit(kind, f, starts, bounds, a, y)
                sse = float(np.sum((y - f(a, p)) ** 2))
                row = {"species": sp, "model": name, "fit": kind, "n_points": n,
                       **{pn: float(v) for pn, v in zip(pnames, p)},
                       "SSE": sse, "AIC": n * np.log(sse / n) + 2 * len(p) if kind == "ls" else np.nan,
                       "frac_points_below": float(np.mean(y <= f(a, p)))}
                for age in AGES:
                    row[f"K({age:g})"] = float(f(np.array([age]), p)[0])
                rows.append(row)
                curves[(sp, name, kind)] = (f, p)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT_DIR, "K_age_curves.csv"), index=False)
    write_json(os.path.join(OUT_DIR, "K_age_curves.json"),
               [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows])
    with pd.option_context("display.width", 200):
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    plot(pts, curves, os.path.join(OUT_DIR, "K_age_curves.png"))
    print(f"Saved to {OUT_DIR}")


def plot(pts, curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = {"PA": "#2a78d6", "SA": "#eb6834"}
    ink2, grid, surf = "#52514e", "#e6e5e0", "#fcfcfb"
    a_max = float(pts.age_at_peak.max()) * 1.03
    xs = np.linspace(0, a_max, 400)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True, facecolor=surf)
    for ax, sp in zip(axes, ("PA", "SA")):
        ax.set_facecolor(surf)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        q = pts[pts.species == sp]
        ax.scatter(q.age_at_peak, q.peak, s=24, color=color[sp], alpha=0.4, edgecolor="none", label="patient peak")
        main = "exponential" if sp == "PA" else "neg_exponential"
        label = "exponential" if sp == "PA" else "negative exponential"
        for name, ls_style, lab in ((main, "-", label), ("linear", ":", "linear")):
            f, p = curves[(sp, name, "ls")]
            ax.plot(xs, f(xs, p), color=color[sp] if name == main else ink2, lw=2.2, ls=ls_style,
                    label=f"{lab}, least squares")
            f, p = curves[(sp, name, "q90")]
            ax.plot(xs, f(xs, p), color=color[sp] if name == main else ink2, lw=1.4, ls="--" if name == main else "-.",
                    label=f"{lab}, 90th percentile")
        for cls, g in q.groupby("age_class"):
            lo, hi = g.age_at_peak.min(), g.age_at_peak.max()
            ax.hlines(g.peak.median(), lo, hi, color="#222", lw=2.5)
            ax.hlines(g.peak.quantile(.9), lo, hi, color="#222", lw=1.2, ls=(0, (2, 2)))
        ax.plot([], [], color="#222", lw=2.5, label="class median")
        ax.plot([], [], color="#222", lw=1.2, ls=(0, (2, 2)), label="class p90")
        ax.set_title(f"{sp}: K_{'p' if sp == 'PA' else 's'}(age), {label}", loc="left", fontweight="bold")
        ax.set_xlabel("Age (years)", color=ink2)
        ax.set_xlim(0, a_max)
        ax.set_ylim(0, 1.08)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                  labelcolor=ink2)
    axes[0].set_ylabel("Peak relative abundance", color=ink2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surf)


if __name__ == "__main__":
    main()
