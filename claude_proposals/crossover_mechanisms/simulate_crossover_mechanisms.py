"""
[Claude proposal, written by Claude, not part of the user's own design]

Five stories for the SA -> PA crossover, simulated as stochastic patient cohorts from birth to age 50.
Every model gets the same treatment, noise, PA exposure and sampling, so the only difference is the
mechanism. Each model is tuned (2 free parameters) to ONE thing: the observed mean PA share
D = P/(S+P) in four age bands, the same information the poster model used. Everything else is then
a prediction we can compare between models, and where possible against the data.

Mechanisms (S = Staphylococcus, P = Pseudomonas, relative abundance, t = age in years)
    M0  drifting K (the poster model)  linear K_s(t), K_p(t) from the data, constant alphas from the
                                       poster fit. Free: none (everything already fitted).
    M1  priority effect                K constant, alpha_sp = alpha_ps = a > 1 (bistable: whoever is
                                       established keeps the airway). PA arrives in Poisson pulses.
                                       Free: a, PA arrival rate lam.
    M2  PA adapts in the host          acute PA (Pa: low K, weak vs SA, fully antibiotic sensitive)
                                       turns into an adapted chronic form (Pc: high K, strong vs SA,
                                       antibiotic tolerant) in random events at rate mu * Pa.
                                       Free: mu, a_c (adapted PA's effect on SA).
    M3  toxin threshold                SA can keep PA out on its own (alpha_ps * K_s > K_p), but PA
                                       kills SA with a quorum-sensing switch: delta * P^4/(P^4+theta^4).
                                       Free: delta, alpha_ps.
    M4  lung-environment feedback      airway damage E (0..1) moves K toward PA (K_s falls, K_p rises).
                                       E drifts up with age (disease progression, g) and PA itself
                                       damages the airway (feedback, c):
                                       dE/dt = (g t/50 + c P^2/(P^2 + 0.15^2) - E) / 3 y.
                                       Free: g, c. A check refits g with c = 0 (no feedback).

Shared by every model
    growth rates r_s, r_p    from single-species stretches with linear K (results .../linear_K/r_refit.csv)
    environmental noise      multiplicative, sigma = 0.8 / sqrt(y) per species
    SA seeding               S starts at 0.02 at birth, plus 0.02 / y immigration
    PA exposure              Poisson pulses of 0.003, 1 per year (M1 fits its own rate)
    treatment                clinic visit every 3 months: PA detected (P > 0.02) -> anti-PA course with
                             probability 0.4 (2 weeks: P killed at 20 / y, S at 4 / y);
                             exacerbations at 0.3 + 0.04 * age per year -> broad course (2 weeks,
                             both killed at 15 / y). Adapted PA (M2) feels 30% of any kill.
                             Deliberately moderate: courses knock abundance down, they rarely clear it.
    sampling                 the data's own sample ages; lognormal observation noise (sigma 0.3);
                             samples with S + P <= 0.02 dropped, as in the data filter

Predictions compared (none of them was used to tune the models)
    1. visit-to-visit dominance flips by age band, against the data's consecutive visits (<= 1 y apart)
    2. individual crossover age (yearly mean D > 0.5 for 3 years running): median, spread, never
    3. abruptness: years from yearly D < 0.2 to D > 0.8 around the crossover
    4. eradication at age 25 (P x 0.01 in PA-dominant patients): does PA come back, and how fast
    5. anti-SA prophylaxis ages 0-3 (extra SA kill 4 / y): does PA come earlier
    6. treatment switched off: band D and flip rate (is treatment what makes visits flip?)
Plus a data check: flip rate in visit pairs that include a treatment / exacerbation visit vs stable pairs
(PRJEB36034, PRJNA423040, the datasets that record clinical state).

Outputs (claude_proposals/crossover_mechanisms/output/, kept apart from the user's results/):
    calibration.csv, signatures.csv, band_fit.csv, flips_by_band.csv, eradication.csv,
    treatment_flips_data.csv, fig1_example_patients.png, fig2_signatures.png

Usage (from the CF_Math folder; about 10-20 minutes):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/crossover_mechanisms/simulate_crossover_mechanisms.py
    add --quick for a fast smoke test (small cohorts, few calibration steps)
"""

import argparse
import json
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
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import fisher_exact  # noqa: E402

from fit_utils import RESULTS, SUBJECT_KEY, load_data  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")   # kept apart from results/

# ---------------- shared settings ----------------
DT, T_END, REC_EVERY = 0.01, 50.0, 5
GRID = np.arange(0, T_END + 1e-9, DT * REC_EVERY)            # recorded every 0.05 y
BANDS, LABELS = [0, 1, 18, 30, np.inf], ["<1", "1-18", "18-30", "30+"]
SIG_ENV, SIG_OBS, DETECT = 0.8, 0.3, 0.02
S0, M_S, INOC, LAM_ARR = 0.02, 0.02, 0.003, 1.0
VISIT, Q_ANTI_PA, COURSE = 0.25, 0.4, 0.04
KILL_PA, KILL_BROAD, TOLERANCE, PROPHY = (4.0, 20.0), (15.0, 15.0), 0.3, 4.0
CAP = 1.5
ERAD_AGE = 25.0

COLORS = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894", "M3": "#f2a600", "M4": "#ee7fac"}
SPECIES = {"S": "#eb6834", "P": "#2a78d6"}
INK, INK2 = "#222222", "#777777"


def exac_rate(t):
    return 0.3 + 0.04 * t


def load_fixed():
    j = json.load(open(os.path.join(RESULTS, "age_groups", "linear_K", "params.json")))
    rr = pd.read_csv(os.path.join(RESULTS, "age_groups", "linear_K", "r_refit.csv")).set_index("param")
    return {"Ks_lin": j["K_linear"]["K_s"], "Kp_lin": j["K_linear"]["K_p"],
            "a_sp": j["alphas"]["constant_all_full"]["alpha_sp"],
            "a_ps": j["alphas"]["constant_all_full"]["alpha_ps"],
            "r_s": float(rr.loc["r_s", "r_linear_K"]), "r_p": float(rr.loc["r_p", "r_linear_K"])}


# name, label, free parameters (name, low, high, start), story
MODELS = {
    "M0": ("drifting K (poster)", [], "host environment drifts with age; competition fixed"),
    "M1": ("priority effect", [("a", 1.0, 3.0, 1.3), ("lam", 0.02, 20.0, 1.0)],
           "first species keeps the airway; PA needs a window to invade"),
    "M2": ("PA adapts in host", [("mu", 0.01, 50.0, 1.0), ("a_c", 0.0, 3.0, 1.0)],
           "acute PA turns into antibiotic-tolerant chronic PA"),
    "M3": ("toxin threshold", [("delta", 0.0, 60.0, 15.0), ("a_ps3", 0.0, 3.0, 1.6)],
           "PA kills SA once dense enough (quorum sensing)"),
    "M4": ("environment feedback", [("g", 0.0, 4.0, 0.6), ("c", 0.0, 1.5, 0.5)],
           "airway damage favours PA, PA causes damage"),
}


def rates(m, t, S, Pa, Pc, E, th, fx):
    """Per-capita growth of S, Pa, Pc and dE/dt."""
    P = Pa + Pc
    rs, rp = fx["r_s"], fx["r_p"]
    zero = np.zeros_like(S)
    if m == "M0":
        Ks = fx["Ks_lin"][0] + fx["Ks_lin"][1] * t
        Kp = fx["Kp_lin"][0] + fx["Kp_lin"][1] * t
        return (rs * (1 - (S + fx["a_sp"] * P) / Ks), rp * (1 - (P + fx["a_ps"] * S) / Kp), zero, zero)
    if m == "M1":
        K, a = 0.5, th["a"]
        return rs * (1 - (S + a * P) / K), rp * (1 - (P + a * S) / K), zero, zero
    if m == "M2":
        gS = rs * (1 - (S + 0.3 * Pa + th["a_c"] * Pc) / 0.45)
        gPa = rp * (1 - (P + 0.35 * S) / 0.15)
        gPc = rp * (1 - (P + 0.35 * S) / 0.70)
        return gS, gPa, gPc, zero
    if m == "M3":
        tox = th["delta"] * P ** 4 / (P ** 4 + 0.15 ** 4)
        return rs * (1 - (S + 0.2 * P) / 0.45) - tox, rp * (1 - (P + th["a_ps3"] * S) / 0.6), zero, zero
    if m == "M4":
        Ks, Kp = 0.55 - 0.35 * E, 0.10 + 0.60 * E
        dE = (th["g"] * t / 50 + th["c"] * P ** 2 / (P ** 2 + 0.15 ** 2) - E) / 3.0
        return (rs * (1 - (S + fx["a_sp"] * P) / Ks), rp * (1 - (P + fx["a_ps"] * S) / Kp), zero, dE)
    raise ValueError(m)


def simulate(m, th, fx, n, seed, treatment=True, prophylaxis=False, eradicate=False):
    """Cohort of n patients from birth to T_END. Returns recorded S, P, E, treatment flags (grid x n)."""
    rng = np.random.default_rng(seed)
    S = np.full(n, S0)
    Pa, Pc, E = np.zeros(n), np.zeros(n), np.zeros(n)
    tpa, tbr = np.zeros(n), np.zeros(n)
    txacc = np.zeros(n, bool)                                            # any course since last record
    steps, vstep, estep = int(round(T_END / DT)), int(round(VISIT / DT)), int(round(ERAD_AGE / DT))
    rec = {k: np.empty((len(GRID), n)) for k in ("S", "P", "E")}
    rec["tx"] = np.zeros((len(GRID), n), bool)
    sq, drift = np.sqrt(DT), 0.5 * SIG_ENV ** 2
    lam = th.get("lam", LAM_ARR)
    for i in range(steps + 1):
        t = i * DT
        if i % REC_EVERY == 0:
            k = i // REC_EVERY
            rec["S"][k], rec["P"][k], rec["E"][k] = S, Pa + Pc, E
            rec["tx"][k] = txacc
            txacc = np.zeros(n, bool)
        if i == steps:
            break
        z, u = rng.standard_normal((3, n)), rng.random((4, n))          # constant shape: common numbers
        if eradicate and i == estep:
            hit = (Pa + Pc) > S
            Pa[hit] *= 0.01
            Pc[hit] *= 0.01
        P = Pa + Pc
        if treatment:
            if i % vstep == 0:
                tpa[(P > DETECT) & (u[0] < Q_ANTI_PA)] = COURSE
            tbr[u[1] < exac_rate(t) * DT] = COURSE
        on_pa, on_br = tpa > 0, tbr > 0
        txacc |= on_pa | on_br
        kS = KILL_PA[0] * on_pa + KILL_BROAD[0] * on_br + (PROPHY if prophylaxis and t < 3 else 0.0)
        kP = KILL_PA[1] * on_pa + KILL_BROAD[1] * on_br
        gS, gPa, gPc, dE = rates(m, t, S, Pa, Pc, E, th, fx)
        arrive = u[2] < lam * DT
        S = np.minimum(S * np.exp((gS - kS - drift) * DT + SIG_ENV * sq * z[0]) + M_S * DT, CAP)
        Pa = np.minimum(Pa * np.exp((gPa - kP - drift) * DT + SIG_ENV * sq * z[1]) + INOC * arrive, CAP)
        if m == "M2":
            Pc = np.minimum(Pc * np.exp((gPc - TOLERANCE * kP - drift) * DT + SIG_ENV * sq * z[2]), CAP)
            Pc = Pc + INOC * (u[3] < th["mu"] * Pa * DT)
        if m == "M4":
            E = np.clip(E + dE * DT, 0, 1)
        tpa, tbr = np.maximum(tpa - DT, 0), np.maximum(tbr - DT, 0)
    return rec


# ---------------- data ----------------
def data_targets(df):
    d = df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > DETECT)].copy()
    d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=LABELS)
    d["D"] = d.P / (d.S + d.P)
    band_obs = d.groupby("band", observed=True).D.mean().reindex(LABELS).to_numpy()
    # consecutive visit pairs within a patient, <= 1 y apart, both passing the filter
    pairs = []
    for _, g in d.sort_values("age_years").groupby(SUBJECT_KEY):
        a, dom, cs = g.age_years.to_numpy(), (g.P > g.S).to_numpy(), g.clinical_state.to_numpy()
        for i in range(len(g) - 1):
            if 0 < a[i + 1] - a[i] <= 1:
                pairs.append((a[i], a[i + 1], dom[i] != dom[i + 1], cs[i], cs[i + 1]))
    pairs = pd.DataFrame(pairs, columns=["a1", "a2", "flip", "cs1", "cs2"])
    pairs["band"] = pd.cut(pairs.a1, BANDS, right=False, labels=LABELS)
    return d, band_obs, pairs


def treatment_flip_check(pairs):
    tx, calm = {"treatment", "exacerbation"}, {"stable", "baseline", "recovery"}
    p = pairs[pairs.cs1.notna() & pairs.cs2.notna()].copy()
    p["kind"] = np.where(p.cs1.isin(tx) | p.cs2.isin(tx), "pair includes treatment/exacerbation",
                         np.where(p.cs1.isin(calm) & p.cs2.isin(calm), "both visits stable/baseline", "other"))
    p = p[p.kind != "other"]
    out = p.groupby("kind").flip.agg(pairs="size", flips="sum", flip_fraction="mean").reset_index()
    tab = [[int(r.flips), int(r.pairs - r.flips)] for r in out.itertuples()]
    out["fisher_p (two-sided)"] = fisher_exact(tab)[1] if len(tab) == 2 else np.nan
    return out


# ---------------- comparing a cohort with the data ----------------
def observe(rec, ages, rng):
    k = np.clip(np.round(ages / (DT * REC_EVERY)).astype(int), 0, len(GRID) - 1)
    j = rng.integers(0, rec["S"].shape[1], len(ages))
    S = rec["S"][k, j] * np.exp(SIG_OBS * rng.standard_normal(len(ages)))
    P = rec["P"][k, j] * np.exp(SIG_OBS * rng.standard_normal(len(ages)))
    return S, P, j


def band_D(rec, d, seed=1):
    S, P, _ = observe(rec, d.age_years.to_numpy(), np.random.default_rng(seed))
    ok = S + P > DETECT
    D = pd.Series(np.where(ok, P / np.maximum(S + P, 1e-12), np.nan))
    return D.groupby(d.band.to_numpy(), observed=True).mean().reindex(LABELS).to_numpy()


def flips(rec, pairs, seed=2):
    rng = np.random.default_rng(seed)
    n = rec["S"].shape[1]
    j = rng.integers(0, n, len(pairs))
    out = []
    for col in ("a1", "a2"):
        k = np.clip(np.round(pairs[col].to_numpy() / (DT * REC_EVERY)).astype(int), 0, len(GRID) - 1)
        S = rec["S"][k, j] * np.exp(SIG_OBS * rng.standard_normal(len(pairs)))
        P = rec["P"][k, j] * np.exp(SIG_OBS * rng.standard_normal(len(pairs)))
        out.append((S, P))
    (S1, P1), (S2, P2) = out
    ok = (S1 + P1 > DETECT) & (S2 + P2 > DETECT)
    f = pd.Series(np.where(ok, (P1 > S1) != (P2 > S2), np.nan))
    return f.groupby(pairs.band.to_numpy(), observed=True).mean().reindex(LABELS).to_numpy()


def yearly_D(rec):
    per = int(round(1 / (DT * REC_EVERY)))
    ny = (len(GRID) - 1) // per
    S = rec["S"][:ny * per].reshape(ny, per, -1).mean(1)
    P = rec["P"][:ny * per].reshape(ny, per, -1).mean(1)
    return P / np.maximum(S + P, 1e-12)                                  # years x patients


def crossover_stats(rec):
    D = yearly_D(rec)
    ny, n = D.shape
    hi = D > 0.5
    run3 = hi[:-2] & hi[1:-1] & hi[2:]
    cross, abrupt = np.full(n, np.nan), np.full(n, np.nan)
    for j in range(n):
        idx = np.flatnonzero(run3[:, j])
        if len(idx) == 0:
            continue
        c = idx[0]
        cross[j] = c + 0.5
        lo = np.flatnonzero(D[:c + 1, j] < 0.2)
        up = np.flatnonzero(D[c:, j] > 0.8)
        if len(lo) and len(up):
            abrupt[j] = (c + up[0]) - lo[-1]
    return cross, abrupt


def eradication_curve(rec_ctrl, rec_erad):
    k0 = int(round(ERAD_AGE / (DT * REC_EVERY))) - 1
    who = rec_ctrl["P"][k0] > rec_ctrl["S"][k0]
    rows = []
    if not who.any():
        return pd.DataFrame({"years after": [0.25, 0.5, 1, 2, 3, 5], "PA dominant, eradicated": np.nan,
                             "PA dominant, control": np.nan}), 0
    for dt_after in (0.25, 0.5, 1, 2, 3, 5):
        k = k0 + 1 + int(round(dt_after / (DT * REC_EVERY)))
        rows.append({"years after": dt_after,
                     "PA dominant, eradicated": float((rec_erad["P"][k, who] > rec_erad["S"][k, who]).mean()),
                     "PA dominant, control": float((rec_ctrl["P"][k, who] > rec_ctrl["S"][k, who]).mean())})
    return pd.DataFrame(rows), int(who.sum())


# ---------------- calibration ----------------
def to_theta(m, z):
    th = {}
    for (name, lo, hi, _), zi in zip(MODELS[m][1], z):
        s = 1 / (1 + np.exp(-zi))                                       # logistic map into the bounds
        th[name] = lo + (hi - lo) * s if lo == 0 else np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * s)
    return th


def to_z(m):
    z = []
    for name, lo, hi, x0 in MODELS[m][1]:
        s = x0 / hi if lo == 0 else (np.log(x0) - np.log(lo)) / (np.log(hi) - np.log(lo))
        s = min(max(s, 1e-3), 1 - 1e-3)
        z.append(np.log(s / (1 - s)))
    return np.array(z)


def calibrate(m, fx, d, band_obs, n, iters):
    if not MODELS[m][1]:
        return {}, float(np.nansum((band_D(simulate(m, {}, fx, n, 11), d) - band_obs) ** 2))
    cache = {}

    def obj(z):
        key = tuple(np.round(z, 6))
        if key not in cache:
            bd = band_D(simulate(m, to_theta(m, z), fx, n, 11), d)
            cache[key] = float(np.sum(np.nan_to_num(bd - band_obs, nan=1.0) ** 2))
            print(f"    {m} {to_theta(m, z)} -> {cache[key]:.4f}", flush=True)
        return cache[key]

    best = None
    for z0 in (to_z(m), to_z(m) + np.array([1.5, -1.5]), to_z(m) + np.array([-1.5, 1.5])):
        res = minimize(obj, z0, method="Nelder-Mead",
                       options={"maxfev": iters, "xatol": 0.05, "fatol": 1e-4, "initial_simplex":
                                np.array([z0, z0 + [1.2, 0], z0 + [0, 1.2]])})
        if best is None or res.fun < best.fun:
            best = res
    return to_theta(m, best.x), float(best.fun)


# ---------------- figures ----------------
def fig_patients(recs, fx, cal, path):
    fig, axes = plt.subplots(len(recs), 3, figsize=(15, 2.3 * len(recs)), sharex=True, sharey=True,
                             facecolor="white")
    for row, (m, rec) in zip(axes, recs.items()):
        cross, _ = crossover_stats(rec)
        has = np.flatnonzero(~np.isnan(cross))
        pick = list(has[np.argsort(cross[has])][[len(has) // 6, len(has) // 2, 5 * len(has) // 6]]) \
            if len(has) >= 6 else list(range(3))
        for ax, j in zip(row, pick):
            ax.plot(GRID, rec["S"][:, j], color=SPECIES["S"], lw=1.1, label="S (Staph)")
            ax.plot(GRID, rec["P"][:, j], color=SPECIES["P"], lw=1.1, label="P (Pseudomonas)")
            tx = rec["tx"][:, j]
            ax.fill_between(GRID, 0, 0.05, where=tx, color="#555555", lw=0, step="mid", label="antibiotic course")
            if m == "M4":
                ax.plot(GRID, rec["E"][:, j], color=INK2, lw=1.2, ls="--", label="airway damage E")
            if not np.isnan(cross[j]):
                ax.axvline(cross[j], color=INK, lw=0.8, ls=":")
            ax.set_ylim(0, 1.05)
            ax.spines[["top", "right"]].set_visible(False)
        row[0].set_ylabel(f"{m}\n{MODELS[m][0]}", fontsize=9, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("Age (years)")
    h, lab = axes[-1][0].get_legend_handles_labels()
    fig.suptitle("Simulated patients (early, typical, late crossover); dotted line = crossover", y=0.995,
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def fig_signatures(sig, bands, flp, erad, path):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), facecolor="white")
    x = np.arange(len(LABELS))
    ms = list(COLORS)

    a = ax[0, 0]
    for m in ms:
        a.plot(x, bands[m], color=COLORS[m], lw=2, marker="o", ms=6, label=f"{m} {MODELS[m][0]}")
    a.plot(x, bands["data"], color=INK, lw=0, marker="s", ms=9, label="data")
    a.set_xticks(x, LABELS)
    a.set_ylabel("Mean PA share D = P/(S+P)")
    a.set_title("A. Tuned to: PA share by age band", loc="left", fontweight="bold", fontsize=10)

    a = ax[0, 1]
    for i, m in enumerate(ms):
        c = sig.loc[m, "_cross"]
        c = c[~np.isnan(c)]
        if len(c):
            parts = a.violinplot([c], positions=[i], widths=0.8, showmedians=True)
            for b in parts["bodies"]:
                b.set_facecolor(COLORS[m])
                b.set_alpha(0.55)
            for k in ("cmedians", "cmins", "cmaxes", "cbars"):
                parts[k].set_color(INK2)
        a.text(i, 51, f"never: {sig.loc[m, 'never crosses by 50 (%)']:.0f}%", ha="center", fontsize=8, color=INK2)
    a.set_xticks(range(len(ms)), ms)
    a.set_ylim(0, 54)
    a.set_ylabel("Age of crossover (years)")
    a.set_title("B. Predicted: individual crossover age", loc="left", fontweight="bold", fontsize=10)

    a = ax[0, 2]
    w = 0.14
    for i, m in enumerate(ms):
        a.bar(x + (i - 2.5) * w, flp[m], width=w - 0.02, color=COLORS[m], label=m)
    a.bar(x + 2.5 * w, flp["data"], width=w - 0.02, color=INK, label="data")
    a.set_xticks(x, LABELS)
    a.set_ylabel("Fraction of visit pairs that flip dominance")
    a.set_title("C. Predicted: visit-to-visit flips (vs data)", loc="left", fontweight="bold", fontsize=10)

    a = ax[1, 0]
    for m in ms:
        e = erad[m]
        a.plot(e["years after"], e["PA dominant, eradicated"], color=COLORS[m], lw=2, marker="o", ms=6, label=m)
    a.set_xlabel(f"Years after eradication at age {ERAD_AGE:g}")
    a.set_ylabel("Share of PA-dominant patients PA-dominant again")
    a.set_ylim(0, 1)
    a.set_title("D. Predicted: does PA come back after eradication?", loc="left", fontweight="bold", fontsize=10)

    a = ax[1, 1]
    v = sig["median crossover, prophylaxis 0-3 y"] - sig["median crossover age"]
    a.bar(range(len(ms)), v.reindex(ms), color=[COLORS[m] for m in ms], width=0.6)
    a.axhline(0, color=INK2, lw=0.8)
    a.set_xticks(range(len(ms)), ms)
    a.set_ylabel("Shift in median crossover age (years)")
    a.set_title("E. Predicted: anti-SA prophylaxis ages 0-3", loc="left", fontweight="bold", fontsize=10)

    a = ax[1, 2]
    for i, m in enumerate(ms):
        a.bar(i - 0.18, sig.loc[m, "flip fraction (all pairs)"], width=0.34, color=COLORS[m])
        a.bar(i + 0.18, sig.loc[m, "flip fraction, no treatment"], width=0.34, color=COLORS[m], alpha=0.4,
              hatch="//", edgecolor="white")
    a.axhline(sig.loc[ms[0], "data flip fraction (all pairs)"], color=INK, lw=1.2, ls="--", label="data")
    a.set_xticks(range(len(ms)), ms)
    a.set_ylabel("Fraction of visit pairs that flip")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    a.legend(handles=[Patch(color=INK2, label="with treatment"),
                      Patch(facecolor=INK2, alpha=0.4, hatch="//", edgecolor="white", label="treatment off"),
                      Line2D([], [], color=INK, ls="--", label="data")], frameon=False, fontsize=8)
    a.set_title("F. Predicted: flips with treatment on vs off", loc="left", fontweight="bold", fontsize=10)

    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    n_cal, n_fin, iters = (60, 150, 8) if args.quick else (250, 800, 45)
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    fx = load_fixed()
    print("fixed:", fx, flush=True)
    df = load_data()
    d, band_obs, pairs = data_targets(df)
    print("observed band D:", np.round(band_obs, 3), "| visit pairs:", len(pairs), flush=True)
    tcheck = treatment_flip_check(pairs)
    tcheck.to_csv(os.path.join(OUT, "treatment_flips_data.csv"), index=False)
    print(tcheck.to_string(index=False), flush=True)
    flp_obs = pairs.groupby("band", observed=True).flip.mean().reindex(LABELS).to_numpy()
    print("observed flip fraction by band:", np.round(flp_obs, 3),
          pairs.groupby("band", observed=True).size().reindex(LABELS).tolist(), flush=True)

    ms = args.models.split(",")
    cal_rows, sig_rows, bands, flp, erad, recs = [], [], {"data": band_obs}, {"data": flp_obs}, {}, {}
    for m in ms:
        print(f"== {m} {MODELS[m][0]}: calibrating", flush=True)
        th, err = calibrate(m, fx, d, band_obs, n_cal, iters)
        cal_rows.append({"model": m, "mechanism": MODELS[m][0], "story": MODELS[m][2], **th,
                         "calibration error (sum sq, 4 bands)": err})
        print(f"   {m} theta {th} err {err:.4f} ({time.time() - t0:.0f}s)", flush=True)
        rec = simulate(m, th, fx, n_fin, 21)
        recs[m] = rec
        rec_er = simulate(m, th, fx, n_fin, 21, eradicate=True)
        rec_pr = simulate(m, th, fx, n_fin, 21, prophylaxis=True)
        rec_nt = simulate(m, th, fx, n_fin, 21, treatment=False)
        bands[m], flp[m] = band_D(rec, d), flips(rec, pairs)
        cross, abrupt = crossover_stats(rec)
        cross_pr, _ = crossover_stats(rec_pr)
        erad[m], n_er = eradication_curve(rec, rec_er)
        sig_rows.append({
            "model": m, "mechanism": MODELS[m][0],
            "band D <1 / 1-18 / 18-30 / 30+": " / ".join(f"{v:.2f}" for v in bands[m]),
            "median crossover age": np.nanmedian(cross),
            "crossover IQR (years)": np.nanpercentile(cross, 75) - np.nanpercentile(cross, 25)
            if np.isfinite(cross).any() else np.nan,
            "never crosses by 50 (%)": 100 * np.isnan(cross).mean(),
            "median abruptness (y, D 0.2 -> 0.8)": np.nanmedian(abrupt) if np.isfinite(abrupt).any() else np.nan,
            "PA back 1 y after eradication (%)":
                100 * erad[m].set_index("years after").loc[1, "PA dominant, eradicated"],
            "PA back 5 y after eradication (%)":
                100 * erad[m].set_index("years after").loc[5, "PA dominant, eradicated"],
            "patients eradicated": n_er,
            "median crossover, prophylaxis 0-3 y": np.nanmedian(cross_pr),
            "band D, no treatment": " / ".join(f"{v:.2f}" for v in band_D(rec_nt, d)),
            "flip fraction (all pairs)": float(np.nanmean(flips_all(rec, pairs))),
            "flip fraction, no treatment": float(np.nanmean(flips_all(rec_nt, pairs))),
            "data flip fraction (all pairs)": float(pairs.flip.mean()),
            "_cross": cross})
        print(f"   {m} done ({time.time() - t0:.0f}s)", flush=True)

    if "M4" in ms:                       # how much does M4 need its feedback? refit g with c = 0
        best = None
        for g in np.arange(0.5, 4.01, 0.25):
            e = float(np.sum((band_D(simulate("M4", {"g": g, "c": 0.0}, fx, n_cal, 11), d) - band_obs) ** 2))
            if best is None or e < best[1]:
                best = (g, e)
        cal_rows.append({"model": "M4 (c = 0)", "mechanism": "environment drift, no PA feedback",
                         "story": "check: M4 with its feedback switched off", "g": best[0], "c": 0.0,
                         "calibration error (sum sq, 4 bands)": best[1]})
        print(f"   M4 without feedback: g {best[0]:.2f} err {best[1]:.4f}", flush=True)
    pd.DataFrame(cal_rows).to_csv(os.path.join(OUT, "calibration.csv"), index=False)
    sig = pd.DataFrame(sig_rows).set_index("model")
    sig.drop(columns="_cross").to_csv(os.path.join(OUT, "signatures.csv"))
    pd.DataFrame(bands, index=LABELS).to_csv(os.path.join(OUT, "band_fit.csv"))
    pd.DataFrame(flp, index=LABELS).to_csv(os.path.join(OUT, "flips_by_band.csv"))
    pd.concat([e.assign(model=m) for m, e in erad.items()]).to_csv(os.path.join(OUT, "eradication.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(pd.DataFrame(cal_rows).to_string(index=False))
        print(sig.drop(columns="_cross").T.to_string())
    if set(ms) == set(MODELS):
        fig_patients(recs, fx, cal_rows, os.path.join(OUT, "fig1_example_patients.png"))
        fig_signatures(sig, bands, flp, erad, os.path.join(OUT, "fig2_signatures.png"))
    print(f"Saved to {OUT} ({time.time() - t0:.0f}s)")


def flips_all(rec, pairs, seed=2):
    """Per-pair flip indicator (NaN where a visit is below detection), all bands together."""
    rng = np.random.default_rng(seed)
    j = rng.integers(0, rec["S"].shape[1], len(pairs))
    out = []
    for col in ("a1", "a2"):
        k = np.clip(np.round(pairs[col].to_numpy() / (DT * REC_EVERY)).astype(int), 0, len(GRID) - 1)
        S = rec["S"][k, j] * np.exp(SIG_OBS * rng.standard_normal(len(pairs)))
        P = rec["P"][k, j] * np.exp(SIG_OBS * rng.standard_normal(len(pairs)))
        out.append((S, P))
    (S1, P1), (S2, P2) = out
    ok = (S1 + P1 > DETECT) & (S2 + P2 > DETECT)
    return np.where(ok, ((P1 > S1) != (P2 > S2)).astype(float), np.nan)


if __name__ == "__main__":
    main()
