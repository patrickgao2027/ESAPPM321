"""
[Claude proposal, written by Claude, not part of the user's own design]

One model, two levels: the user's Lotka-Volterra equilibrium sets WHERE the SA/PA balance sits at each age
(population level, the host environment), and replicator dynamics describe HOW each patient's balance
moves around it (within-patient level, with noise).

    y = log(P/S),  x = P/(S+P) = logistic(y)

    within patient     dy = [ lam * (x*(age) - x) + bT T + bM M + u_i ] dt + s dW
                       y_obs = y + e,  e ~ N(0, tau^2)
    population         each patient's first visit is drawn from the balance the dynamics settle into at
                       that age: y ~ N( logit x*(age), s^2 / (2 lam x*(1-x*)) )   (linearised, capped)

    x*(age)            the set point. LV version: the LV coexistence equilibrium share
                           D* = (Kp - a_ps Ks) / ((Kp - a_ps Ks) + (Ks - a_sp Kp))
                       with the user's linear K_s(age), K_p(age) (results/dupavg/age_groups/linear_K).
                       Only the ratio Kp/Ks enters, so K's overall scale cancels. Where one species is
                       excluded the share is clipped to 0.001 / 0.999.
    lam >= 0           how strongly the balance is pulled back to x*: the stabilising (coexistence-type)
                       feedback. It is the replicator model's -b_c; lam = 0 means no pull at all.
    T, M               treatment/exacerbation and CFTR-modulator visits, u_i patient random effect.

The first visit ties the population level to the data (single-visit patients count too); every later visit
tests the within-patient dynamics. Fitted by an extended Kalman filter likelihood (as in
claude_proposals/replicator_model), maximum likelihood, Hessian standard errors, patient bootstrap.

Set point versions compared (same within-patient part):
    J0 constant        x* the same at every age (no environment)
    J1 LV, poster      x* from the poster fit as it stands (K lines and alphas fixed: a_sp 0.258, a_ps 0.350)
    J2 LV, refit       K lines fixed, a_sp and a_ps estimated jointly with the dynamics
    J4 LV, K fitted    LV shape with the K ratio estimated inside the model (Ks = 1 + q2 age, Kp = q0 + q1 age,
                       alphas at the poster values): the fair LV version for cross-validation, since J1 / J2
                       reuse K lines fitted on all patients
    J3 flexible        any sigmoid in age, x* = lo + (hi - lo) / (1 + exp(-k (age - m))): a benchmark for how
                       well an unconstrained age curve can do
Validation (5-fold patient cross-validation): first-visit prediction from age alone (population level) and
next-visit prediction (within-patient level), against persistence.

Data: pa_sa_fit_dupavg.csv (CF_DATA), samples with S + P > 0.02, all patients, pseudocount 1e-4.

Outputs (claude_proposals/combined_lv_replicator/output/, kept apart from the user's results/): fits.csv, tests.csv, cv.csv, bootstrap.csv,
predictive_check.csv, fig1_set_point.png, fig2_validation.png, fig3_predictive_check.png

Usage (from the CF_Math folder):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/combined_lv_replicator/fit_combined.py
"""

import argparse
import json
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
H_MAX, VCAP, CLIP, DETECT, PSEUDO = 0.005, 50.0, 1e-3, 0.02, 1e-4
# theta layout: mode params p0..p4, lam, bT, bM, log_s, log_tau, log_su, (spare x2)
#   mode 0 constant: p0 = logit x*;  mode 1 LV: p0 = a_sp, p1 = a_ps;  mode 3 flexible: p0..p3 = lo, hi, m, k
VERSIONS = {
    "J0 constant": (0, ["c0"]),
    "J1 LV, poster": (1, []),
    "J2 LV, refit": (1, ["a_sp", "a_ps"]),
    "J3 flexible": (3, ["lo", "hi", "m", "k"]),
    "J4 LV, K fitted": (2, ["q0", "q1", "q2"]),
}
COMMON = ["lam", "bT", "bM", "log_s", "log_tau", "log_su"]
BOUNDS = {"c0": (-10, 10), "a_sp": (0, 1), "a_ps": (0, 1), "lo": (0.002, 0.998), "hi": (0.002, 0.998),
          "m": (0, 50), "k": (0.05, 5), "q0": (0.01, 5), "q1": (-0.2, 0.2), "q2": (-0.018, 0.2), "lam": (0, 200), "bT": (-50, 50), "bM": (-50, 50), "log_s": (-5, 4),
          "log_tau": (-5, 3), "log_su": (-6, 4)}
START = {"c0": 0.0, "a_sp": 0.258, "a_ps": 0.35, "lo": 0.2, "hi": 0.85, "m": 15.0, "k": 0.5, "q0": 0.53, "q1": 0.0158, "q2": -0.0118, "lam": 1.0,
         "bT": 0.0, "bM": 0.0, "log_s": 0.8, "log_tau": 0.6, "log_su": -2.0}
COLORS = {"J0 constant": "#6a4ce2", "J1 LV, poster": "#f47230", "J2 LV, refit": "#257de0",
          "J3 flexible": "#00b894", "J4 LV, K fitted": "#f2a600", "persistence": "#9c9c9c"}
INK, INK2 = "#222222", "#777777"


@njit(cache=True)
def _sig(y):
    return 1.0 / (1.0 + math.exp(-y)) if y > -35 else 0.0


@njit(cache=True)
def ystar(mode, p, K, t):
    """logit of the set point x*(t)."""
    if mode == 0:
        return p[0]
    if mode == 1 or mode == 2:
        if mode == 1:
            Ks = K[0] + K[1] * t
            Kp = K[2] + K[3] * t
            asp, aps = p[0], p[1]
        else:                                   # K ratio estimated: Ks = 1 + p2 t, Kp = p0 + p1 t
            Ks = 1 + p[2] * t
            Kp = p[0] + p[1] * t
            asp, aps = p[3], p[4]
        num_p = Kp - aps * Ks
        num_s = Ks - asp * Kp
        if Ks <= 0 or Kp <= 0:
            x = CLIP if Kp <= 0 else 1 - CLIP
        elif num_p <= 0:
            x = CLIP
        elif num_s <= 0:
            x = 1 - CLIP
        else:
            x = num_p / (num_p + num_s)
    else:
        x = p[0] + (p[1] - p[0]) / (1 + math.exp(-p[3] * (t - p[2])))
    x = min(max(x, CLIP), 1 - CLIP)
    return math.log(x / (1 - x))


@njit(cache=True)
def kalman(mode, p, lam, bT, bM, log_s, log_tau, log_su, K, starts, t, T, M, y, want_pred):
    s2, tau2, su2 = math.exp(2 * log_s), math.exp(2 * log_tau), math.exp(2 * log_su)
    ll_first, ll_within = 0.0, 0.0
    pred = np.full(len(y), np.nan)
    for q in range(len(starts) - 1):
        a, b = starts[q], starts[q + 1]
        ys = ystar(mode, p, K, t[a])
        xs = _sig(ys)
        my, mu = ys, 0.0
        P00 = min(s2 / (2 * lam * xs * (1 - xs) + 1e-12), VCAP)
        P01, P11 = 0.0, su2
        for k in range(a, b):
            if k > a:
                gap = t[k] - t[k - 1]
                n = max(1, int(math.ceil(gap / H_MAX)))
                h = gap / n
                for j in range(n):
                    tt = t[k - 1] + j * h
                    x = _sig(my)
                    xstar = _sig(ystar(mode, p, K, tt))
                    f = lam * (xstar - x) + bT * T[k] + bM * M[k] + mu
                    A = -lam * x * (1 - x)
                    n00 = P00 + h * (2 * (A * P00 + P01) + s2)
                    n01 = P01 + h * (A * P01 + P11)
                    P00, P01 = n00, n01
                    my = my + h * f
            Sk = P00 + tau2
            e = y[k] - my
            if want_pred:
                pred[k] = my
            term = -0.5 * (math.log(2 * math.pi * Sk) + e * e / Sk)
            if k == a:
                ll_first += term
            else:
                ll_within += term
            K0, K1 = P00 / Sk, P01 / Sk
            my += K0 * e
            mu += K1 * e
            P11 = P11 - K1 * K1 * Sk
            P01 = P01 - K0 * K1 * Sk
            P00 = P00 - K0 * K0 * Sk
    return ll_first, ll_within, pred


@njit(cache=True)
def simulate(mode, p, lam, bT, bM, log_s, log_tau, log_su, K, starts, t, T, M, n_rep, seed):
    """Fully generative: first visit from the population level, then the within-patient dynamics."""
    np.random.seed(seed)
    s, tau, su = math.exp(log_s), math.exp(log_tau), math.exp(log_su)
    out = np.empty((n_rep, len(t)))
    for r in range(n_rep):
        for q in range(len(starts) - 1):
            a, b = starts[q], starts[q + 1]
            ys = ystar(mode, p, K, t[a])
            xs = _sig(ys)
            yy = ys + math.sqrt(min(s * s / (2 * lam * xs * (1 - xs) + 1e-12), VCAP)) * np.random.normal()
            u = su * np.random.normal()
            out[r, a] = yy + tau * np.random.normal()
            for k in range(a + 1, b):
                gap = t[k] - t[k - 1]
                n = max(1, int(math.ceil(gap / H_MAX)))
                h = gap / n
                for j in range(n):
                    tt = t[k - 1] + j * h
                    x = _sig(yy)
                    f = lam * (_sig(ystar(mode, p, K, tt)) - x) + bT * T[k] + bM * M[k] + u
                    yy = yy + h * f + s * math.sqrt(h) * np.random.normal()
                out[r, k] = yy + tau * np.random.normal()
    return out


# ---------------- data ----------------
def prepare(df):
    d = df[(df.S + df.P) > DETECT].sort_values(SUBJECT_KEY + ["age_years"])
    d = d[~d.duplicated(SUBJECT_KEY + ["age_years"])].reset_index(drop=True)
    d["y"] = np.log((d.P + PSEUDO) / (d.S + PSEUDO))
    d["T"] = d.clinical_state.isin(["treatment", "exacerbation"]).astype(float)
    d["M"] = d.clinical_state.isin(["ETI", "LUM/IVA"]).astype(float)
    pid = d.groupby(SUBJECT_KEY, sort=False).ngroup().to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(pid)) + 1, len(d)].astype(np.int64)
    return d, {"starts": starts, "t": d.age_years.to_numpy(float), "T": d["T"].to_numpy(float),
               "M": d["M"].to_numpy(float), "y": d.y.to_numpy(float)}


def sub_patients(arr, idx):
    s = arr["starts"]
    rows = np.concatenate([np.arange(s[i], s[i + 1]) for i in idx])
    lens = np.array([s[i + 1] - s[i] for i in idx])
    out = {k: v[rows] for k, v in arr.items() if k != "starts"}
    out["starts"] = np.r_[0, np.cumsum(lens)].astype(np.int64)
    return out


def load_K_and_poster():
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    K = np.array(j["K_linear"]["K_s"] + j["K_linear"]["K_p"], float)
    a = j["alphas"]["constant_all_full"]
    return K, (a["alpha_sp"], a["alpha_ps"])


# ---------------- fitting ----------------
class Version:
    def __init__(self, name, K, poster):
        self.name = name
        self.mode, self.mode_params = VERSIONS[name]
        self.K, self.poster = K, poster

    def names(self, arr):
        n = self.mode_params + COMMON
        if not arr["T"].any():
            n = [v for v in n if v != "bT"]
        if not arr["M"].any():
            n = [v for v in n if v != "bM"]
        return n

    def unpack(self, names, z):
        v = dict(zip(names, z))
        if self.mode == 0:
            p = np.array([v["c0"], 0, 0, 0, 0.0])
        elif self.mode == 1:
            p = np.array([v.get("a_sp", self.poster[0]), v.get("a_ps", self.poster[1]), 0, 0, 0.0])
        elif self.mode == 2:
            p = np.array([v["q0"], v["q1"], v["q2"], self.poster[0], self.poster[1]])
        else:
            p = np.array([v["lo"], v["hi"], v["m"], v["k"], 0.0])
        return p, [v.get(c, 0.0 if c in ("bT", "bM") else START[c]) for c in COMMON]

    def loglik(self, names, z, arr, pred=False):
        p, (lam, bT, bM, ls, lt, lu) = self.unpack(names, z)
        return kalman(self.mode, p, lam, bT, bM, ls, lt, lu, self.K, arr["starts"], arr["t"], arr["T"], arr["M"],
                      arr["y"], pred)

    def fit(self, arr, n_starts=4, seed=0):
        names = self.names(arr)
        rng = np.random.default_rng(seed)

        def nll(z):
            a, b, _ = self.loglik(names, z, arr)
            v = -(a + b)
            return v if np.isfinite(v) else 1e12

        best = None
        for i in range(n_starts):
            z0 = np.array([START[n] for n in names])
            if i:
                z0 = np.array([np.clip(z0[j] + rng.normal(0, 0.3 * (BOUNDS[n][1] - BOUNDS[n][0]) / 4),
                                       *BOUNDS[n]) for j, n in enumerate(names)])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(nll, z0, method="L-BFGS-B", bounds=[BOUNDS[n] for n in names])
            if best is None or res.fun < best.fun:
                best = res
        return names, best.x, -best.fun, nll


def hessian_se(nll, z, names):
    k, h = len(z), 1e-3
    H = np.zeros((k, k))
    f0 = nll(z)
    for i in range(k):
        e_i = np.zeros(k); e_i[i] = h
        H[i, i] = (nll(z + e_i) - 2 * f0 + nll(z - e_i)) / h ** 2
        for j in range(i + 1, k):
            e_j = np.zeros(k); e_j[j] = h
            H[i, j] = H[j, i] = (nll(z + e_i + e_j) - nll(z + e_i - e_j) - nll(z - e_i + e_j)
                                 + nll(z - e_i - e_j)) / (4 * h * h)
    try:
        return np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


def setpoint_curve(ver, names, z, ages):
    p, _ = ver.unpack(names, z)
    return np.array([_sig(ystar(ver.mode, p, ver.K, a)) for a in ages])


# ---------------- validation ----------------
def cv(versions, arr, folds=5, seed=1):
    n = len(arr["starts"]) - 1
    perm = np.random.default_rng(seed).permutation(n)
    preds = {v.name: np.full(len(arr["y"]), np.nan) for v in versions}
    for f in range(folds):
        test = np.sort(perm[f::folds])
        train = np.sort(np.setdiff1d(perm, test))
        tr, te = sub_patients(arr, train), sub_patients(arr, test)
        s = arr["starts"]
        rows = np.concatenate([np.arange(s[i], s[i + 1]) for i in test])
        for v in versions:
            names, z, _, _ = v.fit(tr, n_starts=2, seed=f)
            preds[v.name][rows] = v.loglik(names, z, te, pred=True)[2]
        print(f"   fold {f + 1}/{folds}", flush=True)
    pers = np.full(len(arr["y"]), np.nan)
    s = arr["starts"]
    for q in range(len(s) - 1):
        pers[s[q] + 1:s[q + 1]] = arr["y"][s[q]:s[q + 1] - 1]
    preds["persistence"] = pers
    return preds


def score(preds, arr, d):
    first = np.zeros(len(arr["y"]), bool)
    first[arr["starts"][:-1]] = True
    x_obs = (d.P / (d.S + d.P)).to_numpy()
    rows = []
    for m, p in preds.items():
        for level, mask in (("first visit (population, from age only)", first),
                            ("next visit (within patient)", ~first)):
            ok = mask & np.isfinite(p)
            if not ok.any():
                continue
            err = p[ok] - arr["y"][ok]
            pd_ = (1 / (1 + np.exp(-p[ok]))) > 0.5
            ob = x_obs[ok] > 0.5
            ba = (np.mean(pd_[ob]) + np.mean(~pd_[~ob])) / 2 if ob.any() and (~ob).any() else np.nan
            rows.append({"model": m, "level": level, "n": int(ok.sum()), "RMSE log-ratio": float(np.sqrt(np.mean(err ** 2))),
                         "dominance balanced accuracy": float(ba)})
    return pd.DataFrame(rows)


# ---------------- figures ----------------
def fig_set_point(d, curves, path):
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), facecolor="white", gridspec_kw={"width_ratios": [2.2, 1]})
    x_obs = (d.P / (d.S + d.P)).to_numpy()
    for a, (lo, hi) in zip(ax, ((0, 56), (0, 1.05))):
        m = (d.age_years >= lo) & (d.age_years <= hi)
        a.scatter(d.age_years[m], x_obs[m], s=5, color=INK2, alpha=0.18, lw=0, label="visits")
        edges = np.unique(np.quantile(d.age_years[m], np.linspace(0, 1, 13 if hi > 2 else 9)))
        b = pd.cut(d.age_years[m], edges, include_lowest=True)
        g = pd.DataFrame({"a": d.age_years[m], "x": x_obs[m]}).groupby(b, observed=True)
        a.plot(g.a.mean(), g.x.median(), "s", color=INK, ms=7, label="observed median share")
        for name, (ages, xs) in curves.items():
            sel = (ages >= lo) & (ages <= hi)
            a.plot(ages[sel], xs[sel], color=COLORS[name], lw=2.3, label=name)
        a.set_ylim(-0.02, 1.02)
        a.set_xlabel("Age (years)")
        a.set_ylabel("PA share P/(S+P)")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    ax[0].set_title("A. Set point x*(age): where each version puts the balance", loc="left", fontsize=10,
                    fontweight="bold")
    ax[1].set_title("B. First year of life (zoom)", loc="left", fontsize=10, fontweight="bold")
    ax[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def fig_validation(cvt, path):
    models = ["J0 constant", "J1 LV, poster", "J2 LV, refit", "J4 LV, K fitted", "J3 flexible", "persistence"]
    levels = ["first visit (population, from age only)", "next visit (within patient)"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), facecolor="white")
    for a, col in zip(ax, ("RMSE log-ratio", "dominance balanced accuracy")):
        w = 0.13
        for j, m in enumerate(models):
            vals = []
            for lev in levels:
                r = cvt[(cvt.model == m) & (cvt.level == lev)]
                vals.append(r[col].iloc[0] if len(r) else np.nan)
            a.bar(np.arange(2) + (j - 2.5) * w, vals, width=w - 0.02, color=COLORS[m], label=m)
        a.set_xticks(range(2), ["first visit\n(population: age only)", "next visit\n(within patient)"])
        a.set_ylabel(col + (" (lower is better)" if "RMSE" in col else " (higher is better)"))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
        if "accuracy" in col:
            a.set_ylim(0.4, 1)
    ax[0].set_title("A. Prediction error, 5-fold patient cross-validation", loc="left", fontsize=10,
                    fontweight="bold")
    ax[1].set_title("B. Who is dominant, 5-fold patient cross-validation", loc="left", fontsize=10,
                    fontweight="bold")
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def fig_predictive(d, arr, fitted, path, n_rep=200):
    x_obs = (d.P / (d.S + d.P)).to_numpy()
    edges = np.unique(np.quantile(d.age_years, np.linspace(0, 1, 13)))
    bins = np.clip(np.digitize(d.age_years, edges[1:-1]), 0, len(edges) - 2)
    nb = len(edges) - 1
    centres = np.array([d.age_years[bins == b].mean() for b in range(nb)])
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), facecolor="white")
    for a, stat in zip(ax, ("mean", "median")):
        f = np.mean if stat == "mean" else np.median
        obs = np.array([f(x_obs[bins == b]) for b in range(nb)])
        a.plot(centres, obs, "s", color=INK, ms=8, zorder=5, label=f"observed {stat} share")
        for name in ("J0 constant", "J4 LV, K fitted", "J3 flexible"):
            ver, names, z = fitted[name]
            p, (lam, bT, bM, ls, lt, lu) = ver.unpack(names, z)
            sim = 1 / (1 + np.exp(-simulate(ver.mode, p, lam, bT, bM, ls, lt, lu, ver.K, arr["starts"], arr["t"],
                                             arr["T"], arr["M"], n_rep, 5)))
            per = np.array([[f(sim[r, bins == b]) for b in range(nb)] for r in range(n_rep)])
            lo, med, hi = np.percentile(per, [5, 50, 95], axis=0)
            a.fill_between(centres, lo, hi, color=COLORS[name], alpha=0.15, lw=0)
            a.plot(centres, med, "o-", color=COLORS[name], lw=2, ms=4, label=f"{name} (simulated, 90% band)")
            for b in range(nb):
                rows.append({"model": name, "stat": stat, "age": centres[b], "observed": obs[b], "sim_median": med[b],
                             "sim_5%": lo[b], "sim_95%": hi[b]})
        a.set_xscale("symlog", linthresh=1)
        a.set_xlabel("Age (years, log scale above 1)")
        a.set_ylabel(f"{stat.capitalize()} PA share")
        a.set_ylim(0, 1)
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
        a.set_title(f"{'A' if stat == 'mean' else 'B'}. Fully simulated patients vs data ({stat})", loc="left",
                    fontsize=10, fontweight="bold")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    d, arr = prepare(load_data())
    K, poster = load_K_and_poster()
    npat = len(arr["starts"]) - 1
    multi = int(np.sum(np.diff(arr["starts"]) >= 2))
    print(f"{npat} patients ({multi} with >= 2 visits), {len(d)} visits; K = {np.round(K, 4)}; poster alphas {poster}",
          flush=True)
    versions = [Version(n, K, poster) for n in VERSIONS]

    rows, fitted, lls, curves = [], {}, {}, {}
    ages = np.linspace(0, 55, 1101)
    for v in versions:
        names, z, ll, nll = v.fit(arr)
        se = hessian_se(nll, z, names)
        llf, llw, _ = v.loglik(names, z, arr)
        fitted[v.name] = (v, names, z)
        lls[v.name] = (ll, len(names), llf, llw)
        curves[v.name] = (ages, setpoint_curve(v, names, z, ages))
        row = {"version": v.name, "logLik": ll, "logLik first visits": llf, "logLik later visits": llw,
               "k": len(names), "AIC": 2 * len(names) - 2 * ll}
        for n_, val, e in zip(names, z, se):
            row[n_], row[f"{n_}_se"] = val, e
        xs = curves[v.name][1]
        row["set point at 0.5 / 10 / 20 / 40 y"] = " / ".join(f"{np.interp(a, ages, xs):.2f}" for a in (0.5, 10, 20, 40))
        cross = ages[1:][np.diff(np.sign(xs - 0.5)) > 0]
        row["set point crosses 0.5 at"] = float(cross[0]) if len(cross) else np.nan
        rows.append(row)
        print(f"  {v.name:14s} logLik {ll:9.2f} (first {llf:8.2f}, later {llw:8.2f})  " +
              "  ".join(f"{n_}={val:.3f}±{e:.3f}" for n_, val, e in zip(names, z, se)), flush=True)
    fits = pd.DataFrame(rows)
    fits.to_csv(os.path.join(OUT, "fits.csv"), index=False)

    tests = []
    for a, b, what in (("J1 LV, poster", "J2 LV, refit", "refitting the alphas jointly (J2 vs J1)"),
                       ("J0 constant", "J2 LV, refit", "LV age-dependent set point vs constant (J2 vs J0)"),
                       ("J0 constant", "J4 LV, K fitted", "LV set point with K ratio fitted vs constant (J4 vs J0)"),
                       ("J4 LV, K fitted", "J3 flexible", "flexible age curve vs LV shape (J3 vs J4, not nested)")):
        lr = 2 * (lls[b][0] - lls[a][0])
        dfree = lls[b][1] - lls[a][1]
        nested = "not nested" not in what
        tests.append({"comparison": what, "LR": lr, "df": dfree, "p": float(chi2.sf(max(lr, 0), dfree)) if nested and dfree > 0 else np.nan,
                      "dAIC (second - first)": 2 * dfree - lr})
    # does the stabilising pull matter? refit J2 with lam fixed near zero
    v2 = versions[2]
    names2 = v2.names(arr)
    i_lam = names2.index("lam")
    _, z2, ll2, _ = v2.fit(arr)
    saved = BOUNDS["lam"]
    BOUNDS["lam"] = (0, 1e-6)
    START["lam"] = 0.0
    _, z0, ll0, _ = v2.fit(arr)
    BOUNDS["lam"], START["lam"] = saved, 1.0
    tests.append({"comparison": "stabilising pull lam > 0 vs lam = 0 (J2)", "LR": 2 * (ll2 - ll0), "df": 1,
                  "p": float(0.5 * chi2.sf(max(2 * (ll2 - ll0), 0), 1)), "dAIC (second - first)": np.nan})
    tt = pd.DataFrame(tests)
    tt.to_csv(os.path.join(OUT, "tests.csv"), index=False)

    print(f"== cross-validation ({time.time() - t0:.0f}s)", flush=True)
    cvt = score(cv(versions, arr), arr, d)
    cvt.to_csv(os.path.join(OUT, "cv.csv"), index=False)

    if args.boot:
        print(f"== bootstrap J2 x{args.boot} ({time.time() - t0:.0f}s)", flush=True)
        rng = np.random.default_rng(11)
        bs = []
        v4 = [v for v in versions if v.name == "J4 LV, K fitted"][0]
        for bi in range(args.boot):
            idx = rng.integers(0, npat, npat)
            sub = sub_patients(arr, idx)
            row = {}
            for v, tag in ((v2, "J2"), (v4, "J4")):
                names, z, _, _ = v.fit(sub, n_starts=2, seed=bi)
                dz = dict(zip(names, z))
                xs = setpoint_curve(v, names, z, ages)
                cross = ages[1:][np.diff(np.sign(xs - 0.5)) > 0]
                row[f"{tag} lam"] = dz["lam"]
                row[f"{tag} crossover"] = float(cross[0]) if len(cross) else np.nan
                if tag == "J2":
                    row["J2 a_sp"], row["J2 a_ps"] = dz["a_sp"], dz["a_ps"]
            bs.append(row)
            if (bi + 1) % 10 == 0:
                print(f"   boot {bi + 1}", flush=True)
        bs = pd.DataFrame(bs)
        bs.to_csv(os.path.join(OUT, "bootstrap.csv"), index=False)
        print(bs.describe(percentiles=[0.025, 0.5, 0.975]).T.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)

    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(fits.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(tt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print(cvt.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    fig_set_point(d, curves, os.path.join(OUT, "fig1_set_point.png"))
    fig_validation(cvt, os.path.join(OUT, "fig2_validation.png"))
    fig_predictive(d, arr, fitted, os.path.join(OUT, "fig3_predictive_check.png")).to_csv(
        os.path.join(OUT, "predictive_check.csv"), index=False)
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
