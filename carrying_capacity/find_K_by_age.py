"""
Step 1: carrying capacities as straight lines in age, K(age) = b0 + b1*age, fitted by least squares
to each patient's peak abundance in single-species samples (one peak per patient per age class).
Output: results/carrying_capacity/K_by_age.json (read by later steps) plus csv/png.

Usage (from the CF_Math folder):
    python carrying_capacity/find_K_by_age.py
    python carrying_capacity/find_K_by_age.py --edges 1 18 30      # the version used in the report
    python carrying_capacity/find_K_by_age.py --loss log
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from fit_utils import DATA_PATH, RESULTS, SUBJECT_KEY, load_data, write_json  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "carrying_capacity")
SPECIES = {"PA": ("P", "K_p"), "SA": ("S", "K_s")}
MIN_PATIENTS = 5          # warn below this many patients behind a discrete K
LOG_C = 1e-5


def class_names(edges):
    """
    Readable labels for the age classes defined by `edges`, and the class boundaries.
    edges [1, 18] gives bounds [0, 1, 18, inf] and names ["infant (<1)", "child (1-18)", "adult (18+)"].
    """
    names = []
    bounds = [0.0] + list(edges) + [np.inf]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if lo == 0:
            names.append(f"infant (<{hi:g})" if len(edges) and hi == edges[0] and hi <= 1 else f"<{hi:g}")
        elif np.isinf(hi):
            names.append(f"adult ({lo:g}+)" if lo >= 18 else f"{lo:g}+")
        else:
            names.append(f"child ({lo:g}-{hi:g})" if lo >= 1 and hi <= 18 else f"{lo:g}-{hi:g}")
    return names, bounds


def patient_peaks(df, edges):
    """One row per (species, age class, patient): peak abundance and the age it occurred."""
    names, bounds = class_names(edges)
    # Label each sample with its age class ([lo, hi) intervals).
    df = df.assign(age_class=pd.cut(df["age_years"], bounds, right=False, labels=names))
    rows = []
    for sp, (col, _k) in SPECIES.items():
        # Single-species samples only: e.g. for PA, samples where PA is present and SA is not.
        sub = df[(df["state"] == sp) & (df[col] > 0)]
        # One group per (age class, patient); keep the sample with the highest abundance.
        for (cls, *subj), g in sub.groupby(["age_class"] + SUBJECT_KEY, observed=True):
            i = g[col].idxmax()
            rows.append({"species": sp, "age_class": cls, "dataset": subj[0], "subject": subj[1],
                         "peak": g.at[i, col], "age_at_peak": g.at[i, "age_years"],
                         "n_samples": len(g)})
    pts = pd.DataFrame(rows)
    pts["age_class"] = pd.Categorical(pts["age_class"], categories=names, ordered=True)
    return pts, names, bounds


def fit_linear(age, peak, loss):
    """K(age) = b0 + b1*age. Squared: ordinary least squares. Log: least squares on log scale."""
    b1, b0 = np.polyfit(age, peak, 1)          # ordinary least-squares line (closed form)
    if loss == "squared":
        return float(b0), float(b1)

    a_lo, a_hi = age.min(), age.max()

    def obj(b):
        if min(b[0] + b[1] * a_lo, b[0] + b[1] * a_hi) <= 0:   # K must stay positive over the data
            return 1e10
        return np.sum((np.log(peak + LOG_C) - np.log(b[0] + b[1] * age + LOG_C)) ** 2)

    # Log loss: start Nelder-Mead from the least-squares line, or from a flat line if that
    # line goes negative somewhere in the data range (log of a negative K is undefined).
    start = [max(b0, peak.mean()), 0.0] if min(b0 + b1 * a_lo, b0 + b1 * a_hi) <= 0 else [b0, b1]
    res = minimize(obj, start, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10,
                                                              "maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def plot(pts, disc, lin, bounds, path):
    """Figure: patient peaks vs age for each species, with the class medians and the fitted line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    color = {"PA": "#2a78d6", "SA": "#eb6834"}
    ink2, grid, surf = "#52514e", "#e6e5e0", "#fcfcfb"
    a_max = float(pts["age_at_peak"].max()) * 1.03
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, facecolor=surf)
    for ax, sp in zip(axes, ("PA", "SA")):
        ax.set_facecolor(surf)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        p = pts[pts.species == sp]
        ax.scatter(p.age_at_peak, p.peak, s=26, color=color[sp], alpha=0.45, edgecolor="none",
                   label="patient peak")
        d = disc[disc.species == sp]
        for _, r in d.iterrows():
            lo, hi = r.age_lo, min(r.age_hi, a_max)
            if np.isfinite(r.K):
                ax.hlines(r.K, lo, hi, color=ink2, lw=2.5)
                ax.text((lo + hi) / 2, r.K + 0.03, f"{r.K:.2f} (n={r.n_patients})", ha="center",
                        fontsize=8, color=ink2)
        b0, b1 = lin[sp]
        xs = np.linspace(0, a_max, 200)
        ax.plot(xs, b0 + b1 * xs, color=color[sp], lw=2, ls="--", label="linear K(age)")
        ax.plot([], [], color=ink2, lw=2.5, label="class median")
        for b in bounds[1:-1]:
            ax.axvline(b, color=grid, lw=1.5, ls=":")
        ax.set_title(f"{sp}: K_{'p' if sp == 'PA' else 's'} by age", loc="left", fontweight="bold")
        ax.set_xlabel("Age (years)", color=ink2)
        ax.set_xlim(0, a_max)
        ax.set_ylim(0, 1.08)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right", labelcolor=ink2)
    axes[0].set_ylabel("Peak relative abundance", color=ink2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surf)


def main():
    """Parse options, find the patient peaks, fit discrete and linear K, print and save them."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--edges", type=float, nargs="+", default=[1.0, 18.0],
                   help="age-class boundaries in years (default: 1 18 -> infant/child/adult)")
    p.add_argument("--loss", choices=["squared", "log"], default="squared",
                   help="loss for the linear fit (default: squared)")
    p.add_argument("--no-plot", action="store_true", help="skip the figure")
    p.add_argument("--data", default=DATA_PATH, help="path to pa_sa_fit.csv")
    args = p.parse_args()

    df = load_data(args.data)
    pts, names, bounds = patient_peaks(df, sorted(args.edges))
    os.makedirs(OUT_DIR, exist_ok=True)
    pts.to_csv(os.path.join(OUT_DIR, "K_by_age_points.csv"), index=False)

    # ---- discrete: median patient peak in each age class (with quartiles for spread) ----
    rows = []
    for sp in SPECIES:
        for name, lo, hi in zip(names, bounds[:-1], bounds[1:]):
            q = pts[(pts.species == sp) & (pts.age_class == name)]
            rows.append({"species": sp, "age_class": name, "age_lo": lo, "age_hi": hi,
                         "K": q.peak.median() if len(q) else np.nan, "n_patients": len(q),
                         "q25": q.peak.quantile(.25) if len(q) else np.nan,
                         "q75": q.peak.quantile(.75) if len(q) else np.nan})
    disc = pd.DataFrame(rows)
    disc.to_csv(os.path.join(OUT_DIR, "K_by_age_discrete.csv"), index=False)

    # ---- linear: one straight line per species through all patient peaks ----
    lin = {}
    for sp in SPECIES:
        q = pts[pts.species == sp]
        lin[sp] = fit_linear(q.age_at_peak.to_numpy(), q.peak.to_numpy(), args.loss)

    # ---- report ----
    print("DISCRETE: median patient peak per age class (single-species samples)\n")
    wide = disc.pivot(index="age_class", columns="species", values=["K", "n_patients"])
    wide = wide.reindex(names)
    for name in names:
        kp, ks = wide.loc[name, ("K", "PA")], wide.loc[name, ("K", "SA")]
        npa, nsa = int(wide.loc[name, ("n_patients", "PA")]), int(wide.loc[name, ("n_patients", "SA")])
        print(f"  {name:<16} K_p = {kp:6.3f} (n={npa:>3})   K_s = {ks:6.3f} (n={nsa:>3})"
              + ("   K_p <= K_s" if np.isfinite(kp) and np.isfinite(ks) and kp <= ks else ""))
    thin = disc[disc.n_patients < MIN_PATIENTS]
    for _, r in thin.iterrows():
        print(f"  WARNING: {r.species} in {r.age_class} rests on only {r.n_patients} patient(s).")

    a_max = float(pts.age_at_peak.max())
    print(f"\nLINEAR ({args.loss} loss): K(age) = b0 + b1 * age, age in years")
    for sp, (b0, b1) in lin.items():
        k = SPECIES[sp][1]
        print(f"  {k} = {b0:.4f} {b1:+.5f} * age    K(0) = {b0:.3f}   K({a_max:.0f}) = {b0 + b1 * a_max:.3f}")
        if min(b0, b0 + b1 * a_max) <= 0 or max(b0, b0 + b1 * a_max) > 1:
            print(f"  WARNING: linear {k} leaves (0, 1] within ages 0-{a_max:.0f}; "
                  "clip it or use the discrete classes there.")
    print("\nNote: the discrete K is a median, the linear fit is a mean trend; "
          "they differ when the peaks are skewed.")

    # Saved for the later steps (refit_r_coinfected.py, poster_option2.py, stability_by_age.py, ...).
    write_json(os.path.join(OUT_DIR, "K_by_age.json"), {
        "edges": sorted(args.edges),
        "discrete": [{"age_class": r.age_class, "age_lo": r.age_lo,
                      "age_hi": None if np.isinf(r.age_hi) else r.age_hi,
                      "species": r.species, "K": None if np.isnan(r.K) else float(r.K),
                      "n_patients": int(r.n_patients)} for r in disc.itertuples()],
        "linear": {SPECIES[sp][1]: {"b0": b0, "b1": b1} for sp, (b0, b1) in lin.items()},
        "linear_loss": args.loss, "age_range": [float(pts.age_at_peak.min()), a_max],
    })
    if not args.no_plot:
        plot(pts, disc, lin, bounds, os.path.join(OUT_DIR, "K_by_age.png"))
        print(f"Saved {os.path.join(OUT_DIR, 'K_by_age.png')}")
    print(f"Saved {OUT_DIR}\\K_by_age_points.csv, K_by_age_discrete.csv, K_by_age.json")


if __name__ == "__main__":
    main()
