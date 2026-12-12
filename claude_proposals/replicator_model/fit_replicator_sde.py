"""
[Claude proposal, written by Claude, not part of the user's own design]

Replicator (frequency) dynamics for the PA share, fitted within patients as a stochastic state-space model.

Model. x = P / (S + P) is the PA share, y = logit(x) = log(P / S) the log-ratio. The ratio P / S does not
depend on the other bacteria in the sample, so relative abundance is the right data for it. Two-species
competition written in shares is replicator dynamics, dx/dt = x (1 - x) f, which on the log-ratio scale is
simply dy/dt = f:

    dy = [ b0 + bE E(t) + bc x + bT T(t) + bM M(t) + u_i ] dt + s dW        (process)
    y_obs = y + e,   e ~ N(0, tau^2)                                        (sampling noise)

    E(t)  age (all data: per decade, centred at 20 y; infants: per year, centred at 0.5 y)
    x     current PA share = logistic(y): the COMPETITION term (frequency dependence)
            bc = 0  no competition effect: only environment / treatment move the balance
            bc < 0  the rarer species is favoured: a stable mixed balance (coexistence)
            bc > 0  the commoner species is favoured: tipping point / priority effect (bistable)
    T(t)  1 if the visit is labelled treatment or exacerbation (PRJEB36034, PRJNA423040), else 0
    M(t)  1 on a CFTR modulator (ETI, LUM/IVA), else 0
    u_i   patient random effect on the drift, N(0, su^2)
    s     process noise, tau observation noise (both fitted)

Fitting. Exact-likelihood-style extended Kalman filter per patient (state = [y, u_i], so the random effect is
integrated out), Euler sub-steps of at most 0.005 y between visits, conditioning on each patient's first
visit: only WITHIN-patient change informs the fit, not differences between people of different ages.
Covariates T and M are taken from the visit that ends each interval. Maximum likelihood (L-BFGS-B, several
starts); standard errors from the numerical Hessian; patient bootstrap for bc.

Data. processed/clean/pa_sa_fit_dupavg.csv (CF_DATA), samples with S + P > 0.02, patients with >= 2 such
visits. Zeros: y = log((P + c) / (S + c)) with pseudocount c = 1e-4 (about 1 read in 10,000); sensitivity
runs with c = 1e-3 and 1e-5.

Models compared (nested, by likelihood ratio and AIC):
    null   b0 + u_i                                     (drift and noise only)
    env    b0 + bE E + bT T + bM M + u_i                (environment / treatment, no competition)
    comp   b0 + bc x + u_i                              (competition, no environment)
    full   all terms
Validation: one-step-ahead prediction of the next visit's log-ratio in 5-fold patient cross-validation
(fit on 4/5 of patients, predict the rest), against persistence (next visit = last visit).

Subsets: all data, infants (PRJNA1019921, first year of life), and adults (>= 18 y) as an extra.

Outputs (claude_proposals/replicator_model/output/, kept apart from the user's results/): fits.csv, tests.csv, cv.csv, bootstrap_bc.csv,
sensitivity_pseudocount.csv, predictive_check.csv, fig1_coefficients.png, fig2_predictive_check.png
(each patient simulated forward from their first visit, compared with the data), fig3_prediction.png

Usage (from the CF_Math folder, a few minutes):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/replicator_model/fit_replicator_sde.py
"""

import argparse
import math
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numba import njit  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from fit_utils import RESULTS, SUBJECT_KEY, load_data  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")   # kept apart from results/
PNAMES = ["b0", "bE", "bc", "bT", "bM", "log_s", "log_tau", "log_su"]
MODELS = {"null": ["b0"], "env": ["b0", "bE", "bT", "bM"], "comp": ["b0", "bc"],
          "full": ["b0", "bE", "bc", "bT", "bM"]}
BOUNDS = {"b0": (-50, 50), "bE": (-50, 50), "bc": (-200, 200), "bT": (-50, 50), "bM": (-50, 50),
          "log_s": (-5, 4), "log_tau": (-5, 3), "log_su": (-6, 4)}
H_MAX = 0.005
DETECT = 0.02
COLORS = {"all": "#257de0", "infants": "#f47230", "adults": "#00b894"}
MODEL_COLORS = {"persistence": "#9c9c9c", "null": "#6a4ce2", "env": "#00b894", "comp": "#f2a600",
                "full": "#257de0"}
INK, INK2 = "#222222", "#777777"


# ---------------- likelihood (extended Kalman filter) ----------------
@njit(cache=True)
def _sig(y):
    return 1.0 / (1.0 + math.exp(-y)) if y > -35 else 0.0


@njit(cache=True)
def kalman(theta, starts, t, E, T, M, y, e_scale, e_centre, want_pred):
    b0, bE, bc, bT, bM = theta[0], theta[1], theta[2], theta[3], theta[4]
    s2, tau2, su2 = math.exp(2 * theta[5]), math.exp(2 * theta[6]), math.exp(2 * theta[7])
    ll = 0.0
    pred = np.full(len(y), np.nan)
    for p in range(len(starts) - 1):
        a, b = starts[p], starts[p + 1]
        my, mu = y[a], 0.0
        P00, P01, P11 = tau2, 0.0, su2
        for k in range(a + 1, b):
            gap = t[k] - t[k - 1]
            n = max(1, int(math.ceil(gap / H_MAX)))
            h = gap / n
            for j in range(n):
                tt = t[k - 1] + j * h
                x = _sig(my)
                f = b0 + bE * (tt - e_centre) / e_scale + bc * x + bT * T[k] + bM * M[k] + mu
                A = bc * x * (1 - x)
                n00 = P00 + h * (2 * (A * P00 + P01) + s2)
                n01 = P01 + h * (A * P01 + P11)
                P00, P01 = n00, n01
                my = my + h * f
            Sk = P00 + tau2
            e = y[k] - my
            if want_pred:
                pred[k] = my
            ll += -0.5 * (math.log(2 * math.pi * Sk) + e * e / Sk)
            K0, K1 = P00 / Sk, P01 / Sk
            my += K0 * e
            mu += K1 * e
            P11 = P11 - K1 * K1 * Sk
            P01 = P01 - K0 * K1 * Sk
            P00 = P00 - K0 * K0 * Sk
    return ll, pred


@njit(cache=True)
def simulate_visits(theta, starts, t, T, M, y, e_scale, e_centre, n_rep, seed):
    """Simulated observed log-ratios at every visit, each patient started at their observed first visit."""
    np.random.seed(seed)
    b0, bE, bc, bT, bM = theta[0], theta[1], theta[2], theta[3], theta[4]
    s, tau, su = math.exp(theta[5]), math.exp(theta[6]), math.exp(theta[7])
    out = np.empty((n_rep, len(y)))
    for r in range(n_rep):
        for p in range(len(starts) - 1):
            a, b = starts[p], starts[p + 1]
            yy = y[a]
            u = su * np.random.normal()
            out[r, a] = y[a]
            for k in range(a + 1, b):
                gap = t[k] - t[k - 1]
                n = max(1, int(math.ceil(gap / H_MAX)))
                h = gap / n
                for j in range(n):
                    tt = t[k - 1] + j * h
                    x = _sig(yy)
                    f = b0 + bE * (tt - e_centre) / e_scale + bc * x + bT * T[k] + bM * M[k] + u
                    yy = yy + h * f + s * math.sqrt(h) * np.random.normal()
                out[r, k] = yy + tau * np.random.normal()
    return out


# ---------------- data ----------------
def prepare(df, subset, c):
    d = df[(df.S + df.P) > DETECT].copy()
    if subset == "infants":
        d = d[d.dataset == "PRJNA1019921"]
        e_scale, e_centre = 1.0, 0.5
    else:
        e_scale, e_centre = 10.0, 20.0
        if subset == "adults":
            d = d[d.age_years >= 18]
    d = d.sort_values(SUBJECT_KEY + ["age_years"])
    n = d.groupby(SUBJECT_KEY).age_years.transform("size")
    d = d[n >= 2]
    d = d[~d.duplicated(SUBJECT_KEY + ["age_years"])]
    n = d.groupby(SUBJECT_KEY).age_years.transform("size")
    d = d[n >= 2].reset_index(drop=True)
    d["y"] = np.log((d.P + c) / (d.S + c))
    d["T"] = d.clinical_state.isin(["treatment", "exacerbation"]).astype(float)
    d["M"] = d.clinical_state.isin(["ETI", "LUM/IVA"]).astype(float)
    pid = d.groupby(SUBJECT_KEY, sort=False).ngroup().to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(pid)) + 1, len(d)].astype(np.int64)
    return d, {"starts": starts, "t": d.age_years.to_numpy(float), "E": np.zeros(len(d)),
               "T": d["T"].to_numpy(float), "M": d["M"].to_numpy(float), "y": d.y.to_numpy(float),
               "e_scale": e_scale, "e_centre": e_centre}


def sub_patients(arr, idx):
    """Arrays restricted to the patients numbered in idx (in order)."""
    s = arr["starts"]
    rows = np.concatenate([np.arange(s[i], s[i + 1]) for i in idx])
    lens = np.array([s[i + 1] - s[i] for i in idx])
    out = {k: (v[rows] if isinstance(v, np.ndarray) and k != "starts" else v) for k, v in arr.items()}
    out["starts"] = np.r_[0, np.cumsum(lens)].astype(np.int64)
    return out


# ---------------- fitting ----------------
def free_names(model, arr):
    names = list(MODELS[model])
    if not arr["T"].any():
        names = [n for n in names if n != "bT"]
    if not arr["M"].any():
        names = [n for n in names if n != "bM"]
    return names + ["log_s", "log_tau", "log_su"]


def full_theta(names, z):
    th = np.zeros(8)
    for nme, v in zip(names, z):
        th[PNAMES.index(nme)] = v
    return th


def negll(z, names, arr):
    ll, _ = kalman(full_theta(names, z), arr["starts"], arr["t"], arr["E"], arr["T"], arr["M"], arr["y"],
                   arr["e_scale"], arr["e_centre"], False)
    return -ll if np.isfinite(ll) else 1e12


def fit(model, arr, starts_n=4, seed=0):
    names = free_names(model, arr)
    rng = np.random.default_rng(seed)
    best = None
    for i in range(starts_n):
        z0 = np.array([{"log_s": 0.5, "log_tau": 0.5, "log_su": -1.0}.get(n, 0.0) for n in names])
        if i:
            z0 = z0 + rng.normal(0, [2.0 if n == "bc" else (1.0 if n.startswith("b") else 0.7) for n in names])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(negll, z0, args=(names, arr), method="L-BFGS-B", bounds=[BOUNDS[n] for n in names])
        if best is None or res.fun < best.fun:
            best = res
    return names, best.x, -best.fun


def hessian_se(z, names, arr):
    k, h = len(z), 1e-3
    H = np.zeros((k, k))
    f0 = negll(z, names, arr)
    for i in range(k):
        for j in range(i, k):
            zpp, zpm, zmp, zmm = (z.copy() for _ in range(4))
            zpp[i] += h; zpp[j] += h
            zpm[i] += h; zpm[j] -= h
            zmp[i] -= h; zmp[j] += h
            zmm[i] -= h; zmm[j] -= h
            if i == j:
                zp, zm = z.copy(), z.copy()
                zp[i] += h; zm[i] -= h
                H[i, i] = (negll(zp, names, arr) - 2 * f0 + negll(zm, names, arr)) / h ** 2
            else:
                H[i, j] = H[j, i] = (negll(zpp, names, arr) - negll(zpm, names, arr) - negll(zmp, names, arr)
                                     + negll(zmm, names, arr)) / (4 * h * h)
    try:
        cov = np.linalg.inv(H)
        return np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


def one_step(theta, arr):
    _, pred = kalman(theta, arr["starts"], arr["t"], arr["E"], arr["T"], arr["M"], arr["y"],
                     arr["e_scale"], arr["e_centre"], True)
    return pred


def persistence(arr):
    pred = np.full(len(arr["y"]), np.nan)
    s = arr["starts"]
    for p in range(len(s) - 1):
        pred[s[p] + 1:s[p + 1]] = arr["y"][s[p]:s[p + 1] - 1]
    return pred


def cv(arr, folds=5, seed=1):
    n = len(arr["starts"]) - 1
    perm = np.random.default_rng(seed).permutation(n)
    preds = {m: np.full(len(arr["y"]), np.nan) for m in MODELS}
    rows_of = []
    for f in range(folds):
        test = np.sort(perm[f::folds])
        train = np.sort(np.setdiff1d(perm, test))
        tr, te = sub_patients(arr, train), sub_patients(arr, test)
        s = arr["starts"]
        rows = np.concatenate([np.arange(s[i], s[i + 1]) for i in test])
        rows_of.append(rows)
        for m in MODELS:
            names, z, _ = fit(m, tr, starts_n=2, seed=f)
            preds[m][rows] = one_step(full_theta(names, z), te)
    preds["persistence"] = persistence(arr)
    return preds


def summarize_pred(preds, arr, x_obs):
    out = {}
    y = arr["y"]
    for m, p in preds.items():
        ok = np.isfinite(p)
        err = p[ok] - y[ok]
        dom_ok = ((1 / (1 + np.exp(-p[ok]))) > 0.5) == (x_obs[ok] > 0.5)
        out[m] = {"RMSE log-ratio": float(np.sqrt(np.mean(err ** 2))),
                  "MAE log-ratio": float(np.mean(np.abs(err))),
                  "next-visit dominance accuracy": float(dom_ok.mean()), "n predicted": int(ok.sum())}
    return out


def boot_bc(arr, n_boot, seed=7):
    rng = np.random.default_rng(seed)
    n = len(arr["starts"]) - 1
    vals = []
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        names, z, _ = fit("full", sub_patients(arr, idx), starts_n=2, seed=b)
        vals.append(z[names.index("bc")])
    return np.array(vals)


# ---------------- figures ----------------
def fig_coefficients(fits, path):
    terms = [("bc", "competition (b_c, per unit PA share)"), ("bE", "environment / age (b_E)"),
             ("bT", "treatment / exacerbation (b_T)"), ("bM", "CFTR modulator (b_M)")]
    fig, axes = plt.subplots(1, len(terms), figsize=(16, 3.8), facecolor="white")
    subsets = list(COLORS)
    for ax, (term, label) in zip(axes, terms):
        for i, sname in enumerate(subsets):
            r = fits[(fits.subset == sname) & (fits.model == "full")]
            if r.empty or pd.isna(r.iloc[0][term]):
                ax.text(0, i, "  not estimable (no variation)", va="center", fontsize=8, color=INK2)
                continue
            est, se = r.iloc[0][term], r.iloc[0][f"{term}_se"]
            ax.errorbar(est, i, xerr=1.96 * se, fmt="o", color=COLORS[sname], ms=8, capsize=4, lw=2)
        ax.axvline(0, color=INK2, lw=0.9, ls="--")
        ax.set_yticks(range(len(subsets)), subsets)
        ax.set_ylim(-0.6, len(subsets) - 0.4)
        ax.invert_yaxis()
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("effect on d log(P/S)/dt (per year), 95% CI")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Full replicator model: estimated terms (positive = pushes the balance toward PA)", x=0.01,
                 ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def equilibrium_share(row, ages, e_scale, e_centre):
    """Stable PA share where the drift is zero (u = 0, no treatment / modulator); for the README."""
    g = row["b0"] + row["bE"] * (ages - e_centre) / e_scale
    return np.clip(-g / row["bc"], 0, 1) if row["bc"] < 0 else np.where(g > 0, 1.0, 0.0)


def theta_of(fits, sname, m):
    r = fits[(fits.subset == sname) & (fits.model == m)].iloc[0]
    return np.array([0.0 if pd.isna(r[n]) else r[n] for n in PNAMES])


def fig_predictive(data, fits, path, n_rep=200):
    """Posterior-predictive check: simulate each patient from their first visit with the fitted model and
    compare the mean PA share by age with the data (first visits excluded, they are fixed)."""
    subsets = list(COLORS)
    fig, axes = plt.subplots(1, len(subsets), figsize=(17, 4.8), facecolor="white")
    rows = []
    for ax, sname in zip(axes, subsets):
        d, arr = data[sname]
        later = np.ones(len(d), bool)
        later[arr["starts"][:-1]] = False
        edges = np.unique(np.quantile(d.age_years[later], np.linspace(0, 1, 9)))
        bins = np.clip(np.digitize(d.age_years, edges[1:-1]), 0, len(edges) - 2)
        x_obs = (d.P / (d.S + d.P)).to_numpy()
        centres = np.array([d.age_years[later & (bins == b)].mean() for b in range(len(edges) - 1)])
        obs = np.array([x_obs[later & (bins == b)].mean() for b in range(len(edges) - 1)])
        ax.plot(centres, obs, "s", color=INK, ms=8, label="observed mean share (later visits)", zorder=5)
        for m, col in (("full", COLORS[sname]), ("env", INK2)):
            sim = simulate_visits(theta_of(fits, sname, m), arr["starts"], arr["t"], arr["T"], arr["M"], arr["y"],
                                  arr["e_scale"], arr["e_centre"], n_rep, 3)
            xs = 1 / (1 + np.exp(-sim))
            per = np.array([[xs[r, later & (bins == b)].mean() for b in range(len(edges) - 1)]
                            for r in range(n_rep)])
            lo, med, hi = np.percentile(per, [5, 50, 95], axis=0)
            ax.fill_between(centres, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(centres, med, "o-", color=col, lw=2, ms=5, label=f"{m} model, simulated (90% band)")
            for b in range(len(centres)):
                rows.append({"subset": sname, "model": m, "age": centres[b], "observed": obs[b], "sim_median": med[b],
                             "sim_5%": lo[b], "sim_95%": hi[b]})
        ax.set_ylim(0, 1)
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Mean PA share P/(S+P)")
        ax.set_title(f"{sname}: simulated from each patient's first visit", loc="left", fontsize=10,
                     fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_prediction(cvt, path):
    subsets = [s for s in COLORS if s in cvt.subset.unique()]
    order = ["persistence", "null", "env", "comp", "full"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), facecolor="white")
    w = 0.16
    for ax, col in zip(axes, ("RMSE log-ratio", "next-visit dominance accuracy")):
        for j, m in enumerate(order):
            vals = [cvt[(cvt.subset == s) & (cvt.model == m)][col].iloc[0] for s in subsets]
            ax.bar(np.arange(len(subsets)) + (j - 2) * w, vals, width=w - 0.02, color=MODEL_COLORS[m], label=m)
        ax.set_xticks(range(len(subsets)), subsets)
        ax.set_ylabel(col + (" (lower is better)" if "RMSE" in col else " (higher is better)"))
        ax.set_title(("A. " if "RMSE" in col else "B. ") + col + ", 5-fold patient cross-validation",
                     loc="left", fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        if "accuracy" in col:
            ax.set_ylim(0.5, 1)
    axes[0].legend(frameon=False, fontsize=9, ncol=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--pseudocount", type=float, default=1e-4)
    ap.add_argument("--figs-only", action="store_true", help="redraw figures from fits.csv / cv.csv")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    if args.figs_only:
        fits = pd.read_csv(os.path.join(OUT, "fits.csv"), keep_default_na=False, na_values=[""])
        data = {sname: prepare(df, sname, args.pseudocount) for sname in COLORS}
        fig_coefficients(fits, os.path.join(OUT, "fig1_coefficients.png"))
        fig_predictive(data, fits, os.path.join(OUT, "fig2_predictive_check.png")).to_csv(
            os.path.join(OUT, "predictive_check.csv"), index=False)
        fig_prediction(pd.read_csv(os.path.join(OUT, "cv.csv"), keep_default_na=False), os.path.join(OUT, "fig3_prediction.png"))
        print(f"Figures redrawn in {OUT}")
        return

    rows, tests, cvrows, boots, data = [], [], [], [], {}
    for sname in ("all", "infants", "adults"):
        d, arr = prepare(df, sname, args.pseudocount)
        data[sname] = (d, arr)
        npat = len(arr["starts"]) - 1
        print(f"== {sname}: {npat} patients, {len(d)} visits, ages {d.age_years.min():.2f}-"
              f"{d.age_years.max():.2f}, T visits {int(arr['T'].sum())}, M visits {int(arr['M'].sum())}",
              flush=True)
        lls = {}
        for m in MODELS:
            names, z, ll = fit(m, arr)
            se = hessian_se(z, names, arr)
            lls[m] = (ll, len(names))
            row = {"subset": sname, "model": m, "patients": npat, "visits": len(d), "logLik": ll,
                   "k": len(names), "AIC": 2 * len(names) - 2 * ll}
            for nme in PNAMES:
                row[nme] = np.nan
                row[f"{nme}_se"] = np.nan
            for nme, v, e in zip(names, z, se):
                row[nme], row[f"{nme}_se"] = v, e
            row["s (process sd /sqrt(y))"] = np.exp(row["log_s"])
            row["tau (obs sd)"] = np.exp(row["log_tau"])
            row["su (patient sd)"] = np.exp(row["log_su"])
            rows.append(row)
            print(f"   {m:5s} logLik {ll:9.2f}  " + "  ".join(f"{n}={v:.3f}±{e:.3f}" for n, v, e in
                                                         zip(names, z, se)), flush=True)
        for a, b, what in (("env", "full", "competition term b_c (full vs env)"),
                           ("comp", "full", "environment / treatment terms (full vs comp)"),
                           ("null", "env", "environment / treatment vs drift only (env vs null)"),
                           ("null", "comp", "competition vs drift only (comp vs null)")):
            lr = 2 * (lls[b][0] - lls[a][0])
            dfree = lls[b][1] - lls[a][1]
            tests.append({"subset": sname, "test": what, "LR": lr, "df": dfree,
                          "p": float(chi2.sf(max(lr, 0), dfree)) if dfree > 0 else np.nan,
                          "dAIC (bigger model - smaller)": 2 * dfree - lr})
        print(f"   cross-validation ({time.time() - t0:.0f}s)", flush=True)
        preds = cv(arr)
        x_obs = (d.P / (d.S + d.P)).to_numpy()
        for m, r in summarize_pred(preds, arr, x_obs).items():
            cvrows.append({"subset": sname, "model": m, **r})
        if args.boot:
            print(f"   bootstrap b_c x{args.boot} ({time.time() - t0:.0f}s)", flush=True)
            bc = boot_bc(arr, args.boot)
            boots.append({"subset": sname, "bc_boot_median": np.median(bc), "bc_boot_2.5%": np.percentile(bc, 2.5),
                          "bc_boot_97.5%": np.percentile(bc, 97.5), "share_of_boots_bc<0": float((bc < 0).mean()),
                          "n_boot": len(bc)})

    fits = pd.DataFrame(rows)
    fits.to_csv(os.path.join(OUT, "fits.csv"), index=False)
    tt = pd.DataFrame(tests)
    tt.to_csv(os.path.join(OUT, "tests.csv"), index=False)
    cvt = pd.DataFrame(cvrows)
    cvt.to_csv(os.path.join(OUT, "cv.csv"), index=False)
    if boots:
        pd.DataFrame(boots).to_csv(os.path.join(OUT, "bootstrap_bc.csv"), index=False)

    print(f"== pseudocount sensitivity ({time.time() - t0:.0f}s)", flush=True)
    sens = []
    for c in (1e-3, 1e-4, 1e-5):
        for sname in ("all", "infants", "adults"):
            _, arr = prepare(df, sname, c)
            names, z, ll = fit("full", arr, starts_n=3)
            names_e, _, ll_e = fit("env", arr, starts_n=3)
            se = hessian_se(z, names, arr)
            i = names.index("bc")
            sens.append({"pseudocount": c, "subset": sname, "bc": z[i], "bc_se": se[i],
                         "bE": z[names.index("bE")], "LR competition": 2 * (ll - ll_e)})
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "sensitivity_pseudocount.csv"), index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = ["subset", "model", "logLik", "AIC", "b0", "bE", "bE_se", "bc", "bc_se", "bT", "bT_se", "bM",
                "bM_se", "s (process sd /sqrt(y))", "tau (obs sd)", "su (patient sd)"]
        print(fits[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(tt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print(cvt.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        if boots:
            print(pd.DataFrame(boots).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(pd.DataFrame(sens).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig_coefficients(fits, os.path.join(OUT, "fig1_coefficients.png"))
    fig_predictive(data, fits, os.path.join(OUT, "fig2_predictive_check.png")).to_csv(
        os.path.join(OUT, "predictive_check.csv"), index=False)
    fig_prediction(cvt, os.path.join(OUT, "fig3_prediction.png"))
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
