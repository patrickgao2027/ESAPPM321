"""
Shared helpers: load the data table, pick out patient trajectories for fitting, file locations.
CF_DATA sets the data table and CF_RESULTS the results folder
(report: CF_DATA=processed/clean/pa_sa_fit_dupavg.csv, CF_RESULTS=results/dupavg).
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from baseline_model import competition_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
ORIGINAL_DATA_PATH = os.path.join(ROOT, "processed", "clean", "pa_sa_fit.csv")
# Optional overrides, e.g. to rerun the whole chain on another table into its own results tree:
#   CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python ...
DATA_PATH = os.path.abspath(os.path.join(ROOT, os.environ["CF_DATA"])) if os.environ.get("CF_DATA") else ORIGINAL_DATA_PATH
RESULTS = os.path.abspath(os.path.join(ROOT, os.environ["CF_RESULTS"])) if os.environ.get("CF_RESULTS") else os.path.join(ROOT, "results")
SUBJECT_KEY = ["dataset", "subject"]          # subject IDs can repeat across datasets


# ---------------- Data ----------------
def load_data(path=DATA_PATH):
    """Read the data table, sorted by patient and then by age (later code relies on this order)."""
    df = pd.read_csv(path)
    return df.sort_values(SUBJECT_KEY + ["age_years"]).reset_index(drop=True)


def single_species_stretches(df, species, min_len=3):
    """
    Runs of consecutive samples from one patient where only `species` is present
    (state == "PA" or "SA"). Returns a list of dicts: dataset, subject, t, N.
    """
    col = "P" if species == "PA" else "S"
    stretches = []
    # Walk through each patient's samples in age order; `start` marks where the current run began.
    # The loop goes one past the end so a run that reaches the last sample is still closed off.
    for (ds, subj), g in df.groupby(SUBJECT_KEY, sort=False):
        is_target = (g["state"] == species).to_numpy()
        t_all = g["age_years"].to_numpy()
        n_all = g[col].to_numpy()
        start = None
        for i in range(len(g) + 1):
            inside = i < len(g) and is_target[i]
            if inside and start is None:
                start = i
            elif not inside and start is not None:
                if i - start >= min_len:
                    stretches.append({"dataset": ds, "subject": subj,
                                      "t": t_all[start:i], "N": n_all[start:i]})
                start = None
    return stretches


def coinfected_trajectories(df, mode, min_samples=3):
    """
    Patients infected with both species at least once (some state == "both").

    mode = "coinfected": only the state == "both" samples; patients need >= min_samples of them.
    mode = "full":       every sample from the first "both" sample onward (later single-species
                         samples included); patients need >= min_samples from that point.
    Samples before the first co-infection are dropped: in Lotka-Volterra a species at 0 stays at 0,
    so the model can't start before both are present.

    Returns a list of (t, S, P) arrays.
    """
    trajs = []
    for (_ds, _subj), g in df.groupby(SUBJECT_KEY, sort=False):
        both = (g["state"] == "both").to_numpy()
        if not both.any():
            continue
        if mode == "coinfected":
            g = g[both]
        elif mode == "full":
            g = g.iloc[int(np.argmax(both)):]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if len(g) < min_samples:
            continue
        trajs.append((g["age_years"].to_numpy(), g["S"].to_numpy(), g["P"].to_numpy()))
    return trajs


# ---------------- Model ----------------
def _rhs(t, y, r_s, r_p, K_s, K_p, a_sp, a_ps):
    """Treat negative populations as 0 so the solver can't blow up."""
    return competition_model(t, np.maximum(y, 0), r_s, r_p, K_s, K_p, a_sp, a_ps)


def simulate_lv(theta, t, y0):
    """
    theta = (r_s, r_p, K_s, K_p, alpha_sp, alpha_ps); y0 = [S0, P0].
    Returns array (2, len(t)) with rows [S, P] at the times t, or None if the solver failed.
    """
    t_u, inv = np.unique(t, return_inverse=True)      # handle repeated timepoints
    if len(t_u) == 1:
        return np.tile(np.array(y0, dtype=float)[:, None], len(t))
    sol = solve_ivp(_rhs, (t_u[0], t_u[-1]), y0, t_eval=t_u, args=tuple(theta),
                    method="LSODA")
    if not sol.success or sol.y.shape[1] != len(t_u) or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y[:, inv]


def residual_sum(data, model, loss="squared", c=1e-5):
    """Sum of squared residuals, on the original or log scale (model clipped at 0 for log)."""
    data = np.asarray(data, dtype=float)
    model = np.asarray(model, dtype=float)
    if loss == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sum((np.log(data + c) - np.log(np.maximum(model, 0) + c)) ** 2)
    return np.sum((data - model) ** 2)


def coexistence_point(K_s, K_p, a_sp, a_ps):
    """Coexistence fixed point (S*, P*) of the LV model; (nan, nan) if a_sp*a_ps = 1."""
    den = 1 - a_sp * a_ps
    if den == 0:
        return np.nan, np.nan
    return (K_s - a_sp * K_p) / den, (K_p - a_ps * K_s) / den


# ---------------- Passing parameters between stages ----------------
def write_json(path, obj):
    """Save fitted values so the next stage can read them (creates the folder if needed)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_json(path, what):
    """Load an earlier stage's output; stop with a clear message if that stage hasn't been run."""
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}\nRun the {what} step first (or pass the values on the command line).")
    with open(path) as f:
        return json.load(f)


K_JSON = os.path.join(RESULTS, "carrying_capacity", "K_selected.json")
R_JSON = os.path.join(RESULTS, "growth_rates", "r_selected.json")
