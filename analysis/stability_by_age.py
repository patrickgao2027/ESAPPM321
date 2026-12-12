"""
Table Y: fixed points and Jacobian eigenvalues of the option 2 model with K frozen at chosen ages,
settling times (1/|lambda|, 3/|lambda|), and the ages where K_s = K_p, S* = P* and S* = 0.
Output: <RESULTS>/stability/ (stability_by_age.csv, coexistence_table.csv, key_ages.csv).

Run on the averaged table (PowerShell):
    $env:CF_DATA="processed/clean/pa_sa_fit_dupavg.csv"; $env:CF_RESULTS="results/dupavg"
    python analysis/stability_by_age.py
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from baseline_model import calculate_equilibria, calculate_stability  # noqa: E402
from fit_utils import RESULTS, load_data  # noqa: E402

DEFAULT_AGES = [0.1, 5, 10, 15, 19.1, 25, 30, 40, 50]


def load_params():
    """Read the K lines and the fitted r and alphas. Returns a dict of plain floats."""
    lin = json.load(open(os.path.join(RESULTS, "carrying_capacity", "K_by_age.json")))["linear"]
    fit = json.load(open(os.path.join(RESULTS, "r_refit_coinfected", "params.json")))["full"]
    return {
        "Ks0": lin["K_s"]["b0"], "Ks1": lin["K_s"]["b1"],   # K_s(age) = Ks0 + Ks1 * age
        "Kp0": lin["K_p"]["b0"], "Kp1": lin["K_p"]["b1"],   # K_p(age) = Kp0 + Kp1 * age
        "r_s": fit["r_s"], "r_p": fit["r_p"],
        "a_sp": fit["alpha_sp"], "a_ps": fit["alpha_ps"],
    }


def K_at(p, age):
    """Carrying capacities at one age."""
    return p["Ks0"] + p["Ks1"] * age, p["Kp0"] + p["Kp1"] * age


def classify(eigs, kind):
    """Name the fixed point type from its two eigenvalues (adds node/focus to baseline_model's label)."""
    if kind != "Stable":
        return kind
    return "stable focus" if np.any(np.abs(np.imag(eigs)) > 1e-12) else "stable node"


def key_ages(p):
    """Ages where K_s = K_p, S* = P*, and S* = 0 (all linear in age, so solved exactly)."""
    a_sp, a_ps = p["a_sp"], p["a_ps"]
    k_cross = (p["Ks0"] - p["Kp0"]) / (p["Kp1"] - p["Ks1"])
    e_cross = (((1 + a_ps) * p["Ks0"] - (1 + a_sp) * p["Kp0"])
               / ((1 + a_sp) * p["Kp1"] - (1 + a_ps) * p["Ks1"]))
    s_zero = (p["Ks0"] - a_sp * p["Kp0"]) / (a_sp * p["Kp1"] - p["Ks1"])
    return k_cross, e_cross, s_zero


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ages", type=float, nargs="+", default=DEFAULT_AGES, help="ages (years) to analyse")
    args = ap.parse_args()

    p = load_params()
    out_dir = os.path.join(RESULTS, "stability")
    os.makedirs(out_dir, exist_ok=True)
    print(f"r_s={p['r_s']:.3f}  r_p={p['r_p']:.3f}  a_sp={p['a_sp']:.4f}  a_ps={p['a_ps']:.4f}  "
          f"(a_sp*a_ps = {p['a_sp'] * p['a_ps']:.3f})")

    rows, table = [], []
    for age in args.ages:
        Ks, Kp = K_at(p, age)
        eqs = calculate_equilibria(Ks, Kp, p["a_sp"], p["a_ps"])
        for name, label in (("Extinction", "E0"), ("SA-only", "ES"), ("PA-only", "EP"), ("Coexistence", "E*")):
            S, P = eqs[name]
            feasible = S >= 0 and P >= 0
            eigs, kind = calculate_stability(S, P, p["r_s"], p["r_p"], Ks, Kp, p["a_sp"], p["a_ps"])
            eigs = np.sort_complex(eigs)
            rows.append({"age": age, "point": label, "S": S, "P": P, "feasible": feasible,
                         "eig1": eigs[0], "eig2": eigs[1], "type": classify(eigs, kind)})
            if label == "E*":
                slow = np.max(np.real(eigs))   # least negative eigenvalue = slowest direction
                table.append({
                    "age": age, "K_s": Ks, "K_p": Kp, "S_star": S, "P_star": P,
                    "PA_share": P / (S + P) if feasible else np.nan,
                    "eig_fast": np.real(eigs[0]), "eig_slow": slow, "type": classify(eigs, kind),
                    "settle_63pct_y": 1 / abs(slow) if slow < 0 else np.nan,
                    "settle_5pct_y": 3 / abs(slow) if slow < 0 else np.nan,
                })

    st = pd.DataFrame(rows)
    tab = pd.DataFrame(table)
    st.to_csv(os.path.join(out_dir, "stability_by_age.csv"), index=False)
    tab.to_csv(os.path.join(out_dir, "coexistence_table.csv"), index=False)

    k_cross, e_cross, s_zero = key_ages(p)
    max_age = float(load_data().age_years.max())
    pd.DataFrame([
        {"quantity": "K lines cross (K_s = K_p)", "age_years": k_cross},
        {"quantity": "equilibrium crossover (S* = P*)", "age_years": e_cross},
        {"quantity": "S* reaches 0 (E* leaves the feasible region)", "age_years": s_zero},
        {"quantity": "oldest age in the data", "age_years": max_age},
    ]).to_csv(os.path.join(out_dir, "key_ages.csv"), index=False)

    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160):
        print("\nTable Y: coexistence point E* by age")
        print(tab.to_string(index=False))
        print("\nFixed point types by age")
        print(st.pivot(index="age", columns="point", values="type").to_string())
    print(f"\nK lines cross at {k_cross:.1f} y; S* = P* at {e_cross:.1f} y; "
          f"S* = 0 at {s_zero:.1f} y; oldest age in data {max_age:.1f} y")
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
