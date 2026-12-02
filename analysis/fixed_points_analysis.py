"""
Fixed points, stability and phase portraits for one Lotka-Volterra parameter set.

For each K_p / K_s ratio it prints all four fixed points (extinction, SA-only, PA-only,
coexistence), their feasibility, eigenvalues and stability, and saves a phase portrait.

Outputs:
    results/fixed_points/fixed_point_<run-name>.txt
    results/phase_portraits/<run-name>/phase_portrait_ratio_<ratio>.png

Usage (from the CF_Math folder):
    python analysis/fixed_points_analysis.py                 # defaults: 6-param joint fit, ratio sweep
    python analysis/fixed_points_analysis.py --run-name staged_full \
        --r-s 8.55 --r-p 6.10 --K-s 0.421 --K-p 0.670 --alpha-sp 0.610 --alpha-ps 1.421
    python analysis/fixed_points_analysis.py --K-ratios 0.5 1 2 5
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))
from baseline_model import calculate_equilibria, calculate_stability  # noqa: E402
from plot_phase_portrait import plot_phase_portrait                   # noqa: E402

# Defaults: best 6-parameter joint fit (fits_all_params_squared_coexist.csv)
DEFAULTS = {
    "run_name": "all_params_squared_coexist",
    "r_s": 3.802671252657776,
    "r_p": 1.649759695002141,
    "alpha_sp": 0.1766390696341425,
    "alpha_ps": 0.3729492255259051,
    "K_s": 0.1466558988791206,
    "K_ratios": [0.01, 0.1, 0.2, 0.3, 0.4471205721640094, 0.5, 0.6],   # as previously hard-coded
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default=DEFAULTS["run_name"],
                   help="names the output folder and text file")
    p.add_argument("--r-s", type=float, default=DEFAULTS["r_s"])
    p.add_argument("--r-p", type=float, default=DEFAULTS["r_p"])
    p.add_argument("--K-s", type=float, default=DEFAULTS["K_s"])
    p.add_argument("--alpha-sp", type=float, default=DEFAULTS["alpha_sp"])
    p.add_argument("--alpha-ps", type=float, default=DEFAULTS["alpha_ps"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--K-p", type=float, default=None,
                   help="analyse exactly this K_p (one ratio, K_p / K_s)")
    g.add_argument("--K-ratios", type=float, nargs="+", default=None,
                   help="list of K_p / K_s ratios to sweep")
    args = p.parse_args()

    r_s, r_p, K_s = args.r_s, args.r_p, args.K_s
    alpha_sp, alpha_ps = args.alpha_sp, args.alpha_ps
    if args.K_p is not None:
        K_ratios = [args.K_p / K_s]
    else:
        K_ratios = args.K_ratios or DEFAULTS["K_ratios"]

    out_dir = os.path.join(ROOT, "results", "phase_portraits", args.run_name)
    os.makedirs(out_dir, exist_ok=True)

    output_lines = []

    def log(line=""):
        print(line)
        output_lines.append(line)

    log("=" * 65)
    log(f"FIXED POINT ANALYSIS: {args.run_name}")
    log(f"K_s = {K_s}  |  alpha_sp = {alpha_sp}  |  alpha_ps = {alpha_ps}")
    log(f"r_s = {r_s}  |  r_p = {r_p}")
    log(f"alpha_sp * alpha_ps = {alpha_sp * alpha_ps:.4f}  (> 1 => coexistence unstable)")
    log("=" * 65)

    for ratio_exact in K_ratios:
        K_p = ratio_exact * K_s            # exact K_p; the rounded ratio is only for labels
        ratio = round(ratio_exact, 6)

        log(f"\n{'=' * 65}")
        log(f"Kp/Ks = {ratio}   (K_s={K_s}, K_p={K_p})")
        log(f"  alpha_sp*K_p/K_s = {alpha_sp * K_p / K_s:.4f}   alpha_ps*K_s/K_p = {alpha_ps * K_s / K_p:.4f}"
            "   (both < 1 => positive coexistence point)")
        log(f"{'=' * 65}")

        equilibria = calculate_equilibria(K_s, K_p, alpha_sp, alpha_ps)

        # --- Fixed points and feasibility ---
        log("\nFIXED POINTS")
        log("-" * 55)
        log(f"  {'Name':<14} {'S*':>10}  {'P*':>10}  {'Feasible'}")
        log(f"  {'-'*14} {'-'*10}  {'-'*10}  {'-'*8}")
        for name, values in equilibria.items():
            if values is None:
                log(f"  {name:<14} {'--':>10}  {'--':>10}  denom=0, no unique FP")
            else:
                S, P = values
                log(f"  {name:<14} {S:>10.4f}  {P:>10.4f}  {'yes' if S >= 0 and P >= 0 else 'NO'}")

        # --- Eigenvalues and stability ---
        log("\nSTABILITY ANALYSIS")
        log("-" * 55)
        for name, values in equilibria.items():
            if values is None:
                log(f"\n  {name}: denom=0, skipped")
                continue
            S, P = values
            eigenvalues, numerical_stability = calculate_stability(
                S, P, r_s, r_p, K_s, K_p, alpha_sp, alpha_ps)
            log(f"\n  {name}")
            log(f"    Feasible:    {'yes' if S >= 0 and P >= 0 else 'NO'}")
            log(f"    Eigenvalues: {np.round(eigenvalues, 6)}")
            log(f"    Stability:   {numerical_stability}")

        # --- Phase portrait ---
        plot_phase_portrait(ratio, K_s, K_p, r_s, r_p, alpha_sp, alpha_ps, equilibria, out_dir)

    log("\n" + "=" * 65)
    log("Done.")

    fp_dir = os.path.join(ROOT, "results", "fixed_points")
    os.makedirs(fp_dir, exist_ok=True)
    out_path = os.path.join(fp_dir, f"fixed_point_{args.run_name}.txt")
    with open(out_path, "w") as f:
        f.write("\n".join(output_lines))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
