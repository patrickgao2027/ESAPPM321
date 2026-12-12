"""
[Claude proposal, written by Claude, not part of the user's own design]

Survival (time-to-event) analysis of SA and PA: does one species change how fast the other is acquired or lost?

Time scale is age (from birth). Patients enter at their first visit (left truncation: time before the first
visit is not counted), and events are recorded at the visit where they are first seen. Covariates are taken
from the PREVIOUS visit (lagged), so a species is never "explained" by something measured at the same time.
Presence = genus relative abundance > 0.01 (the table's pa_present / sa_present), all samples kept (a sample
with neither species counts as neither present).

Analyses
  A. First PA detection, infants (PRJNA1019921). Patients PA-free at their first visit; Cox model, covariate
     = SA present at the previous visit (and, separately, log10 SA abundance). Sensitivity: PA thresholds 0.05
     and 0.10, and "persistent PA" (detected at 2 visits in a row). Cumulative incidence (Kaplan-Meier with
     left truncation) and an interval-censored Weibull model with SA at the first visit.
  B. First PA detection, all patients pooled, stratified by dataset (each dataset its own baseline hazard).
  C. Transition hazards (recurrent events, every interval counted, robust standard errors by patient). The
     competition hypothesis predicts:
        PA acquisition  (PA absent -> present)   given SA present   HR < 1  (SA protects)
        PA loss         (PA present -> absent)   given SA present   HR > 1
        SA acquisition  (SA absent -> present)   given PA present   HR < 1  (PA suppresses SA)
        SA loss         (SA present -> absent)   given PA present   HR > 1
     run for infants, adults (>= 18 y) and all (stratified by dataset).
  D. Dominance switches in the datasets that record clinical state (PRJEB36034, PRJNA423040): SA -> PA and
     PA -> SA switches between consecutive visits (S + P > 0.02 at both), covariate = treatment or
     exacerbation label at either visit. Tests "the flips come from treatment".

Cox models: statsmodels PHReg (Efron ties, entry times for left truncation, dataset strata). Confidence intervals
and p-values from a 300-replicate patient-cluster bootstrap (statsmodels' robust covariance is NaN with entry
times); naive model p-values are reported alongside.

Outputs (claude_proposals/survival_analysis/output/, kept apart from the user's results/):
    hazard_ratios.csv (with risk-set and event counts), weibull_infants.csv, fig1_infant_first_pa.png, fig2_hazard_ratios.png

Usage (from the CF_Math folder; about 50 minutes, almost all of it the bootstrap):
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv python claude_proposals/survival_analysis/fit_survival.py
"""

import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from statsmodels.duration.hazard_regression import PHReg  # noqa: E402
from statsmodels.duration.survfunc import SurvfuncRight  # noqa: E402

from fit_utils import SUBJECT_KEY, load_data  # noqa: E402

OUT = os.path.join(HERE, "output")
INFANT_DS = "PRJNA1019921"
LABELLED = ("PRJEB36034", "PRJNA423040")
INK, INK2 = "#222222", "#777777"
C_SA, C_NOSA = "#eb6834", "#2a78d6"
GROUP_COLORS = {"infants": "#f47230", "adults": "#00b894", "all (by dataset)": "#257de0"}


def prepare():
    d = load_data().sort_values(SUBJECT_KEY + ["age_years"])
    d = d[~d.duplicated(SUBJECT_KEY + ["age_years"])].reset_index(drop=True)
    d["pid"] = d.dataset + ":" + d.subject.astype(str)
    d["tx"] = d.clinical_state.isin(["treatment", "exacerbation"])
    return d


# ---------------- episode builders ----------------
def first_event_episodes(d, pa_th=0.01, persistent=False):
    """(start, stop] intervals until first PA detection; patients PA-free at first visit only."""
    rows = []
    for pid, g in d.groupby("pid", sort=False):
        if len(g) < 2:
            continue
        t, P, S = g.age_years.to_numpy(), g.P.to_numpy(), g.S.to_numpy()
        pa = P > pa_th
        sa = g.sa_present.to_numpy()
        if pa[0]:
            continue
        for k in range(1, len(g)):
            if persistent:
                ev = pa[k] and k + 1 < len(g) and pa[k + 1]
            else:
                ev = pa[k]
            rows.append({"pid": pid, "dataset": g.dataset.iloc[0], "start": t[k - 1], "stop": t[k], "event": int(ev),
                         "sa_prev": int(sa[k - 1]), "log10_S_prev": np.log10(S[k - 1] + 1e-4)})
            if ev:
                break
    return pd.DataFrame(rows)


def transition_episodes(d, at_risk_col, event_when, cov_col):
    """Recurrent intervals at risk (at_risk_col True at the start visit); event if the state changes."""
    rows = []
    for pid, g in d.groupby("pid", sort=False):
        t = g.age_years.to_numpy()
        r = g[at_risk_col].to_numpy()
        c = g[cov_col].to_numpy()
        for k in range(1, len(g)):
            if r[k - 1] == event_when[0]:
                rows.append({"pid": pid, "dataset": g.dataset.iloc[0], "start": t[k - 1], "stop": t[k],
                             "event": int(r[k] == event_when[1]), "cov": int(c[k - 1])})
    return pd.DataFrame(rows)


def switch_episodes(d):
    rows = []
    for pid, g in d[d.dataset.isin(LABELLED)].groupby("pid", sort=False):
        g = g[(g.S + g.P) > 0.02]
        t, dom, tx = g.age_years.to_numpy(), (g.P > g.S).to_numpy(), g.tx.to_numpy()
        for k in range(1, len(g)):
            rows.append({"pid": pid, "dataset": g.dataset.iloc[0], "start": t[k - 1], "stop": t[k],
                         "from": "PA" if dom[k - 1] else "SA", "event": int(dom[k] != dom[k - 1]),
                         "cov": int(tx[k - 1] or tx[k])})
    return pd.DataFrame(rows)


# ---------------- models ----------------
N_BOOT = 300


def _fit_beta(ep, cov, strata):
    kw = {"entry": ep.start.to_numpy(float), "ties": "efron"}
    if strata and ep.dataset.nunique() > 1:
        kw["strata"] = ep.dataset.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = PHReg(ep.stop.to_numpy(float), ep[[cov]].to_numpy(float), status=ep.event.to_numpy(int), **kw).fit()
    return float(res.params[0]), float(res.bse[0])


def cox(ep, cov, strata=False, seed=0):
    """Cox HR with a patient-cluster bootstrap (statsmodels' robust covariance returns NaN with entry times)."""
    from scipy.stats import norm
    ep = ep[ep.stop > ep.start].reset_index(drop=True)
    out = {"intervals": len(ep), "patients": ep.pid.nunique(), "events": int(ep.event.sum()),
           "events with covariate = 1": int(ep.event[ep[cov] == 1].sum()),
           "intervals with covariate = 1": int((ep[cov] == 1).sum())}
    if ep.event.sum() < 3 or ep[cov].nunique() < 2:
        return {**out, "HR": np.nan, "CI low": np.nan, "CI high": np.nan, "p": np.nan, "note": "too few events"}
    b, se_naive = _fit_beta(ep, cov, strata)
    rng = np.random.default_rng(seed)
    groups = {k: v.index.to_numpy() for k, v in ep.groupby("pid")}
    keys = list(groups)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(keys), len(keys), replace=True)
        parts = []
        for j, i in enumerate(pick):
            part = ep.loc[groups[keys[i]]].copy()
            part["pid"] = f"b{j}"
            parts.append(part)
        bs = pd.concat(parts, ignore_index=True)
        if bs.event.sum() < 2 or bs[cov].nunique() < 2:
            continue
        try:
            bb, _ = _fit_beta(bs, cov, strata)
            if np.isfinite(bb) and abs(bb) < 20:
                boots.append(bb)
        except Exception:
            pass
    boots = np.array(boots)
    se = boots.std(ddof=1) if len(boots) > 20 else se_naive
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) > 20 else (b - 1.96 * se, b + 1.96 * se))
    return {**out, "HR": float(np.exp(b)), "CI low": float(np.exp(lo)), "CI high": float(np.exp(hi)),
            "p": float(2 * norm.sf(abs(b / se))), "p (naive SE)": float(2 * norm.sf(abs(b / se_naive))),
            "bootstrap reps": len(boots), "note": ""}


def weibull_interval(d, pa_th=0.01):
    """Interval-censored Weibull for first PA in infants, with SA at the first visit; left-truncated."""
    rows = []
    for pid, g in d[d.dataset == INFANT_DS].groupby("pid", sort=False):
        if len(g) < 2:
            continue
        t, pa, sa = g.age_years.to_numpy(), (g.P > pa_th).to_numpy(), g.sa_present.to_numpy()
        if pa[0]:
            continue
        hit = np.flatnonzero(pa)
        if len(hit):
            rows.append((t[0], t[hit[0] - 1], t[hit[0]], 1, int(sa[0])))
        else:
            rows.append((t[0], t[-1], np.inf, 0, int(sa[0])))
    a0, L, R, ev, sa0 = map(np.array, zip(*rows))

    def S(x, lam, k):
        return np.exp(-(np.maximum(x, 0) / lam) ** k)

    def nll(z):
        b0, b1, logk = z
        k = np.exp(logk)
        lam = np.exp(b0 + b1 * sa0)
        trunc = S(a0, lam, k)
        lik = np.where(ev == 1, S(L, lam, k) - S(np.where(np.isfinite(R), R, 1e9), lam, k), S(L, lam, k))
        return -np.sum(np.log(np.clip(lik, 1e-300, None)) - np.log(np.clip(trunc, 1e-300, None)))

    best = min((minimize(nll, z0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
                for z0 in ([0, 0, 0], [-0.5, 0.3, 0.5], [0.5, -0.3, -0.3])), key=lambda r: r.fun)
    b0, b1, logk = best.x
    k = np.exp(logk)
    # standard error of b1 by numerical Hessian
    h = 1e-4
    H = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            e_i, e_j = np.eye(3)[i] * h, np.eye(3)[j] * h
            H[i, j] = (nll(best.x + e_i + e_j) - nll(best.x + e_i - e_j) - nll(best.x - e_i + e_j)
                       + nll(best.x - e_i - e_j)) / (4 * h * h)
    se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    med = lambda lam: lam * np.log(2) ** (1 / k)  # noqa: E731
    return pd.DataFrame([{"patients": len(a0), "events": int(ev.sum()), "SA at first visit (n)": int(sa0.sum()),
                          "shape k": k, "median age of first PA, no SA at entry (y)": med(np.exp(b0)),
                          "median age of first PA, SA at entry (y)": med(np.exp(b0 + b1)),
                          "time ratio (SA vs no SA)": np.exp(b1),
                          "time ratio 95% CI": f"{np.exp(b1 - 1.96 * se[1]):.2f}-{np.exp(b1 + 1.96 * se[1]):.2f}",
                          "HR (SA vs no SA) = time ratio^-k": np.exp(-k * b1)}]), (a0, L, R, ev, sa0)


# ---------------- figures ----------------
def fig_infant(ep_first, path):
    last = ep_first.groupby("pid").agg(entry=("start", "min"), stop=("stop", "max"), event=("event", "max"))
    sa0 = ep_first.sort_values("start").groupby("pid").sa_prev.first()
    last["sa0"] = sa0
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), facecolor="white")
    for a, groups in zip(ax, ((("all infants", last, INK),),
                              (("SA at first visit", last[last.sa0 == 1], C_SA),
                               ("no SA at first visit", last[last.sa0 == 0], C_NOSA)))):
        for lab, g, col in groups:
            sf = SurvfuncRight(g.stop.to_numpy(), g.event.to_numpy(), entry=g.entry.to_numpy())
            tt = np.r_[g.entry.min(), sf.surv_times]
            ci = np.r_[0, 1 - sf.surv_prob]
            a.step(tt, ci, where="post", color=col, lw=2.2, label=f"{lab} (n = {len(g)}, events = {int(g.event.sum())})")
        a.set_xlabel("Age (years)")
        a.set_ylabel("Cumulative share with PA detected")
        a.set_ylim(0, 1)
        a.legend(frameon=False, fontsize=8.5, loc="upper left")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    ax[0].set_title("A. Infants: first PA detection (PA > 1%), left-truncated KM", loc="left", fontsize=10,
                    fontweight="bold")
    ax[1].set_title("B. By SA status at the first visit (descriptive)", loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def fig_forest(hr, path):
    h = hr[hr.HR.notna()].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(h) + 1.6), facecolor="white")
    y = np.arange(len(h))[::-1]
    for yi, (_, r) in zip(y, h.iterrows()):
        col = GROUP_COLORS.get(r.group, INK2)
        ax.plot([r["CI low"], r["CI high"]], [yi, yi], color=col, lw=2.2)
        ax.plot(r.HR, yi, "o", color=col, ms=7)
        ax.text(1.02, yi, f"{r.HR:.2f} ({r['CI low']:.2f}-{r['CI high']:.2f}), p = {r.p:.2g}; "
                f"{r.events} events", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
    ax.axvline(1, color=INK2, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y, [f"{r.analysis}  [{r.group}]" for _, r in h.iterrows()], fontsize=8.5)
    ax.set_xlabel("Hazard ratio (log scale), 95% CI. Left of 1 = slower, right of 1 = faster")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Hazard ratios: does one species change the other's acquisition or loss? Does treatment flip "
                 "dominance?", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.subplots_adjust(right=0.62)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = prepare()
    inf = d[d.dataset == INFANT_DS]
    adults = d[d.age_years >= 18]
    rows = []

    def add(analysis, group, expectation, res):
        rows.append({"analysis": analysis, "group": group, "competition / hypothesis predicts": expectation, **res})

    # A. infants, first PA
    ep = first_event_episodes(inf)
    add("A. first PA (>1%) ~ SA present before", "infants", "HR < 1", cox(ep, "sa_prev"))
    add("A. first PA (>1%) ~ log10 SA abundance before", "infants", "HR < 1", cox(ep, "log10_S_prev"))
    for th in (0.05, 0.10):
        add(f"A. first PA (>{th:.0%}) ~ SA present before", "infants", "HR < 1",
            cox(first_event_episodes(inf, pa_th=th), "sa_prev"))
    add("A. first persistent PA (2 visits) ~ SA present before", "infants", "HR < 1",
        cox(first_event_episodes(inf, persistent=True), "sa_prev"))
    fig_infant(ep, os.path.join(OUT, "fig1_infant_first_pa.png"))
    wb, _ = weibull_interval(d)
    wb.to_csv(os.path.join(OUT, "weibull_infants.csv"), index=False)

    # B. all, first PA, stratified
    add("B. first PA (>1%) ~ SA present before", "all (by dataset)", "HR < 1",
        cox(first_event_episodes(d), "sa_prev", strata=True))

    # C. transitions
    trans = (("PA acquisition ~ SA present", "pa_present", (False, True), "sa_present", "HR < 1"),
             ("PA loss ~ SA present", "pa_present", (True, False), "sa_present", "HR > 1"),
             ("SA acquisition ~ PA present", "sa_present", (False, True), "pa_present", "HR < 1"),
             ("SA loss ~ PA present", "sa_present", (True, False), "pa_present", "HR > 1"))
    for name, risk, when, cov, exp in trans:
        for group, sub, strata in (("infants", inf, False), ("adults", adults, True), ("all (by dataset)", d, True)):
            add(f"C. {name}", group, exp, cox(transition_episodes(sub, risk, when, cov), "cov", strata=strata))

    # D. dominance switches vs treatment
    sw = switch_episodes(d)
    for frm, lab in (("SA", "SA -> PA switch"), ("PA", "PA -> SA switch")):
        add(f"D. {lab} ~ treatment/exacerbation visit", "adults (labelled datasets)", "HR > 1 if treatment flips",
            cox(sw[sw["from"] == frm], "cov", strata=True))
    sw_any = sw.copy()
    add("D. any dominance switch ~ treatment/exacerbation visit", "adults (labelled datasets)",
        "HR > 1 if treatment flips", cox(sw_any, "cov", strata=True))

    hr = pd.DataFrame(rows)
    hr.to_csv(os.path.join(OUT, "hazard_ratios.csv"), index=False)
    fig_forest(hr, os.path.join(OUT, "fig2_hazard_ratios.png"))
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(hr[["analysis", "group", "competition / hypothesis predicts", "patients", "intervals", "events",
                  "events with covariate = 1", "HR", "CI low", "CI high", "p", "p (naive SE)", "note"]].to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
        print(wb.T.to_string())
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
