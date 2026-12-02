"""
Step 1 of the staged fit: carrying capacities K_s (SA) and K_p (PA).

K = a summary of each patient's PEAK abundance. By default the peaks come from
single-species samples (PA-only for K_p, SA-only for K_s), where there's no
competitor holding the species down, and the summary is the median across patients.

Outputs:
    results/carrying_capacity/K_estimates.csv   every source x statistic, for comparison
    results/carrying_capacity/K_selected.json   the K_s, K_p used by later steps

Usage (from the CF_Math folder):
    python carrying_capacity/find_K.py
    python carrying_capacity/find_K.py --method p90
    python carrying_capacity/find_K.py --source all --method max
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import pandas as pd  # noqa: E402

from fit_utils import DATA_PATH, K_JSON, RESULTS, SUBJECT_KEY, load_data, write_json  # noqa: E402

OUT_DIR = os.path.join(RESULTS, "carrying_capacity")

# Which samples count for each source, per species
SOURCES = {
    "single":     {"PA": lambda d: d["state"] == "PA", "SA": lambda d: d["state"] == "SA"},
    "all":        {"PA": lambda d: d["P"] >= 0,        "SA": lambda d: d["S"] >= 0},
    "coinfected": {"PA": lambda d: d["state"] == "both", "SA": lambda d: d["state"] == "both"},
}
STATS = {
    "median": lambda s: s.median(),
    "p90":    lambda s: s.quantile(0.90),
    "max":    lambda s: s.max(),
}


def patient_peaks(df, species, source):
    col = "P" if species == "PA" else "S"
    sub = df[SOURCES[source][species](df)]
    peaks = sub.groupby(SUBJECT_KEY)[col].max()
    return peaks[peaks > 0]                       # patients where the species was ever seen


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=list(SOURCES), default="single",
                   help="which samples define each patient's peak (default: single)")
    p.add_argument("--method", choices=list(STATS), default="median",
                   help="summary across patients' peaks (default: median)")
    p.add_argument("--data", default=DATA_PATH, help="path to pa_sa_fit.csv")
    args = p.parse_args()

    df = load_data(args.data)

    rows = []
    for source in SOURCES:
        for species in ("PA", "SA"):
            peaks = patient_peaks(df, species, source)
            row = {"species": species, "source": source, "n_patients": len(peaks)}
            row.update({stat: (f(peaks) if len(peaks) else float("nan"))
                        for stat, f in STATS.items()})
            rows.append(row)
    table = pd.DataFrame(rows)

    os.makedirs(OUT_DIR, exist_ok=True)
    table.to_csv(os.path.join(OUT_DIR, "K_estimates.csv"), index=False)

    print("Per-patient peak abundance, summarized across patients:\n")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    pick = table.set_index(["species", "source"])
    K_p = float(pick.loc[("PA", args.source), args.method])
    K_s = float(pick.loc[("SA", args.source), args.method])
    selected = {
        "K_s": K_s, "K_p": K_p, "method": args.method, "source": args.source,
        "n_patients_PA": int(pick.loc[("PA", args.source), "n_patients"]),
        "n_patients_SA": int(pick.loc[("SA", args.source), "n_patients"]),
    }
    write_json(K_JSON, selected)

    print(f"\nSelected ({args.method} of {args.source} peaks):  K_s = {K_s:.4f}   K_p = {K_p:.4f}"
          f"   (K_p / K_s = {K_p / K_s:.3f})")
    if K_p <= K_s:
        print("WARNING: K_p <= K_s, which breaks the assumption that PA has the larger carrying capacity.")
    print(f"Saved {os.path.join(OUT_DIR, 'K_estimates.csv')}")
    print(f"Saved {K_JSON}")


if __name__ == "__main__":
    main()
