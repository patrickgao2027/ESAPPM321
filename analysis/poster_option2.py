"""
Figures and tables for option 2: K lines, equilibrium vs age, PA share, dominance accuracy
(balanced accuracy), Spearman trend per patient, and R^2 on co-infected trajectories.
Output: <RESULTS>/poster_option2/ (figures fig1-fig8, dominance_metrics.csv, trend.csv, r2_option2.csv).
Run fit_linear_K_age.py, refit_r_coinfected.py and simulate_trajectories.py first.

Usage:
    CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python analysis/poster_option2.py
"""

import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("model", "age_groups", "analysis"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fit_utils import RESULTS, coinfected_trajectories, load_data  # noqa: E402
from fit_linear_K_age import Kage, equilibrium  # noqa: E402

OUT = os.path.join(RESULTS, "poster_option2")
C = {"S": "#eb6834", "P": "#2a78d6"}
INK, INK2, GRID, SURF = "#1d2420", "#52514e", "#e6e5e0", "#fcfcfb"
BANDS = [0, 1, 18, 30, np.inf]
BAND_LABELS = ["<1", "1-18", "18-30", "30+"]
CLASSES = ["infant (<1)", "child (1-18)", "adult (18+)"]
STATES = ["SA", "both", "PA", "none"]


def style(ax):
    """Shared plot styling (background, grid, no top/right axis lines)."""
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def copy(src, name):
    """Copy a figure or table made by another script into the output folder (warn if it is missing)."""
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT, name))
    else:
        print(f"missing (run its script first): {src}")


def dominance(obs, pred):
    """
    Agreement between observed and predicted dominance labels (1 = PA-dominant, 0 = SA-dominant):
    accuracy, hit rate for each class, and balanced accuracy (mean of the two hit rates).
    """
    obs, pred = np.asarray(obs), np.asarray(pred)
    tpr = (pred[obs == 1] == 1).mean() if (obs == 1).any() else np.nan
    tnr = (pred[obs == 0] == 0).mean() if (obs == 0).any() else np.nan
    return {"n": len(obs), "pct_PA_dominant_obs": 100 * obs.mean(), "accuracy": (obs == pred).mean(),
            "balanced_accuracy": np.nanmean([tpr, tnr]),
            "hit_rate_PA": tpr, "hit_rate_SA": tnr}


def main():
    """Load the fitted parameters, compute every table, draw figures 3, 5, 6 and 7, copy the rest."""
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    df["pid"] = df.dataset + "|" + df.subject.astype(str)      # unique patient ID across studies
    K = Kage()
    q = json.load(open(os.path.join(RESULTS, "r_refit_coinfected", "params.json")))["full"]
    j = {"r_s": q["r_s"], "r_p": q["r_p"]}
    a_sp, a_ps = q["alpha_sp"], q["alpha_ps"]
    # Coexistence point at age(s) a, clipped at 0 where it leaves the positive quadrant.
    eq = lambda a: tuple(np.maximum(v, 0) for v in equilibrium(np.asarray(a, float), a_sp, a_ps, K))
    # K_s(a) = K_p(a) and (1 + a_ps) K_s(a) = (1 + a_sp) K_p(a) are both linear in a, so solve exactly.
    # The second is S* = P*: subtracting the two formulas for S* and P* gives this condition.
    k_cross = (K.s0 - K.p0) / (K.p1 - K.s1)
    e_cross = ((1 + a_ps) * K.s0 - (1 + a_sp) * K.p0) / ((1 + a_sp) * K.p1 - (1 + a_ps) * K.s1)
    sim = os.path.join(RESULTS, "simulations", "option2_full_rrefit", "crossover_summary.csv")
    sim_cross = pd.read_csv(sim).query("start_age <= 10").crossover_median.median() if os.path.exists(sim) else np.nan

    # ---------- parameters ----------
    pd.DataFrame([
        {"parameter": "K_s(age)", "value": f"{K.s0:.4f} {K.s1:+.5f}·age", "source": "linear fit to per-patient single-species SA peaks"},
        {"parameter": "K_p(age)", "value": f"{K.p0:.4f} {K.p1:+.5f}·age", "source": "linear fit to per-patient single-species PA peaks"},
        {"parameter": "r_s", "value": f"{j['r_s']:.3f} per year", "source": "fitted with the alphas to co-infected trajectories (full mode), K(age) fixed"},
        {"parameter": "r_p", "value": f"{j['r_p']:.3f} per year", "source": "fitted with the alphas to co-infected trajectories (full mode), K(age) fixed"},
        {"parameter": "alpha_sp", "value": f"{a_sp:.4f}", "source": f"fitted with r; at its upper limit {q['alpha_sp_limit']:.4f} (S* > 0 at the oldest age in the data)"},
        {"parameter": "alpha_ps", "value": f"{a_ps:.4f}", "source": "fitted with r to co-infected trajectories (full mode)"},
        {"parameter": "K lines cross (K_s = K_p)", "value": f"{k_cross:.1f} y", "source": "from the two K lines"},
        {"parameter": "equilibrium crossover (S* = P*)", "value": f"{e_cross:.1f} y", "source": "(1+a_ps)K_s = (1+a_sp)K_p"},
        {"parameter": "simulated crossover (runs started at age 10 or younger)", "value": f"{sim_cross:.2f} y", "source": "analysis/simulate_trajectories.py --option 2 --r-source coinfected"},
    ]).to_csv(os.path.join(OUT, "params_option2.csv"), index=False)

    # ---------- dominance: does the model pick the right dominant species? ----------
    # Compared models: option 2; K(age) with no competition; always guessing the more common species.
    sets = {
        "all samples with PA or SA": df[df.state.isin(["PA", "SA", "both"]) & (df.S + df.P > 0.02)],
        "co-infected samples only": df[(df.state == "both") & (df.S + df.P > 0.02)],
        "single-species samples only": df[df.state.isin(["PA", "SA"]) & (df.S + df.P > 0.02)],
    }
    rows, band_rows = [], []
    for sname, d in sets.items():
        d = d.copy()
        obs = (d.P > d.S).astype(int).to_numpy()
        a = d.age_years.to_numpy()
        s2, p2 = eq(a)
        models = {"option 2 (linear K + competition)": (p2 > s2).astype(int),
                  "K only, no competition (alphas = 0)": (K.Kp(a) > K.Ks(a)).astype(int),
                  "baseline: always the majority species": np.full(len(a), int(obs.mean() >= 0.5))}
        for m, pred in models.items():
            rows.append({"sample_set": sname, "model": m, **dominance(obs, pred)})
        d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
        d["obs"] = obs
        d["opt2"] = models["option 2 (linear K + competition)"]
        b = d.groupby("band", observed=True).agg(samples=("obs", "size"), patients=("pid", "nunique"),
                                                 pct_PA_dominant_data=("obs", "mean"),
                                                 pct_PA_dominant_option2=("opt2", "mean"))
        b[["pct_PA_dominant_data", "pct_PA_dominant_option2"]] *= 100
        b.insert(0, "sample_set", sname)
        band_rows.append(b.reset_index())
    dom = pd.DataFrame(rows)
    dom.to_csv(os.path.join(OUT, "dominance_metrics.csv"), index=False)
    pd.concat(band_rows).to_csv(os.path.join(OUT, "band_dominance.csv"), index=False)

    # ---------- R^2: predicting individual visits along each co-infected trajectory ----------
    # Benchmarks: the overall mean, the mean of each age band, and persistence (first value carried forward).
    import fit_linear_K_age as flk
    r2rows = []
    for mode in ("coinfected", "full"):
        trajs = coinfected_trajectories(df, mode, 3)
        c, carry = flk.scores(trajs, (j["r_s"], j["r_p"]), (a_sp, a_ps), K)
        sst = np.sum((c["S"] - c["S"].mean()) ** 2) + np.sum((c["P"] - c["P"].mean()) ** 2)
        sse = np.sum((c["S"] - c["Sh"]) ** 2) + np.sum((c["P"] - c["Ph"]) ** 2)
        ages = np.concatenate([t[1:] for t, _S, _P in trajs])
        bd = pd.DataFrame({"S": c["S"], "P": c["P"], "band": pd.cut(ages, BANDS, right=False)})
        bm = bd.groupby("band", observed=True)[["S", "P"]].transform("mean")
        ss_band = np.sum((bd.S - bm.S) ** 2) + np.sum((bd.P - bm.P) ** 2)
        r2rows.append({"trajectories": mode, "patients": len(trajs), "n_scored": len(c["S"]),
                       "R2_vs_mean": 1 - sse / sst, "R2_of_ageband_means_alone": 1 - ss_band / sst,
                       "R2_persistence": 1 - carry / sst})
    m = pd.DataFrame(r2rows)
    m.to_csv(os.path.join(OUT, "r2_option2.csv"), index=False)

    # ---------- trend: does a patient's PA share rise with age? (data only, no model) ----------
    tr = []
    for sname in ("all samples with PA or SA", "co-infected samples only"):
        d = sets[sname]
        d = d.assign(D=d.P / (d.S + d.P))
        pm = d.groupby("pid").agg(age=("age_years", "mean"), D=("D", "mean"))
        r, pv = stats.spearmanr(pm.age, pm.D)
        tr.append({"sample_set": sname, "patients": len(pm), "samples": len(d), "spearman_rho": r, "p_value": pv})
    pd.DataFrame(tr).to_csv(os.path.join(OUT, "trend.csv"), index=False)

    # ---------- transitions: state (SA / both / PA / none) now vs at the patient's next sample ----------
    trans = []
    for _k, g in df.groupby(["dataset", "subject"]):
        g = g.sort_values("age_years")
        s, a = g.state.to_numpy(), g.age_years.to_numpy()
        for i in range(len(g) - 1):
            cls = CLASSES[0] if a[i] < 1 else CLASSES[1] if a[i] < 18 else CLASSES[2]
            trans.append({"age_class": cls, "from": s[i], "to": s[i + 1]})
    trans = pd.DataFrame(trans)
    tt = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), facecolor=SURF)
    for ax, cls in zip(axes, CLASSES):
        q = trans[trans.age_class == cls]
        ct = pd.crosstab(q["from"], q["to"]).reindex(index=STATES, columns=STATES, fill_value=0)
        pr = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0)
        for f in STATES:
            for t in STATES:
                tt.append({"age_class": cls, "from": f, "to": t, "count": int(ct.loc[f, t]),
                           "row_total": int(ct.loc[f].sum()), "probability": pr.loc[f, t]})
        ax.imshow(pr.to_numpy(float), cmap="Greens", vmin=0, vmax=1)
        for i in range(4):
            for k in range(4):
                v = pr.iloc[i, k]
                if np.isfinite(v):
                    ax.text(k, i, f"{v:.2f}\n({ct.iloc[i, k]})", ha="center", va="center", fontsize=9,
                            color="white" if v > 0.55 else INK)
        ax.set_xticks(range(4), ["SA only", "both", "PA only", "neither"])
        ax.set_yticks(range(4), [f"{s} (n={int(ct.loc[s].sum())})".replace("SA ", "SA only ").replace("PA ", "PA only ")
                                 .replace("none", "neither") for s in STATES])
        ax.set_xlabel("State at the next sample", color=INK2)
        ax.set_title(cls, loc="left", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("State now", color=INK2)
    fig.suptitle("Observed transitions between consecutive samples of the same patient (row = probability, (count))",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig7_transition_matrix.png"), dpi=150, facecolor=SURF)
    plt.close(fig)
    pd.DataFrame(tt).to_csv(os.path.join(OUT, "transitions.csv"), index=False)

    # ---------- fig 3: S*(age) and P*(age) ----------
    ages = np.linspace(0.05, 55, 500)
    s2, p2 = eq(ages)
    fig, ax = plt.subplots(figsize=(9, 5.4), facecolor=SURF)
    style(ax)
    ax.plot(ages, s2, color=C["S"], lw=3, label="S. aureus (S*)")
    ax.plot(ages, p2, color=C["P"], lw=3, label="P. aeruginosa (P*)")
    ax.axvline(e_cross, color=INK, lw=1, ls=":")
    ax.annotate(f"crossover at {e_cross:.1f} years", (e_cross, 0.6), xytext=(6, 0), textcoords="offset points",
                fontsize=10)
    ax.set_xlabel("Age (years)", color=INK2)
    ax.set_ylabel("Equilibrium relative abundance", color=INK2)
    ax.set_ylim(0, 0.8)
    ax.set_xlim(0, 55)
    ax.set_title("Model equilibrium shifts from SA to PA with age", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_equilibrium_option2.png"), dpi=150, facecolor=SURF)
    plt.close(fig)

    # ---------- fig 5: PA share vs age: patient means, band means, model D* and the no-competition line ----------
    d = sets["all samples with PA or SA"].copy()
    d["D"] = d.P / (d.S + d.P)
    pm = d.groupby("pid").agg(age=("age_years", "mean"), D=("D", "mean"), n=("D", "size"))
    d["band"] = pd.cut(d.age_years, BANDS, right=False, labels=BAND_LABELS)
    bm = d.groupby("band", observed=True).agg(age=("age_years", "median"), D=("D", "mean"))
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURF)
    style(ax)
    ax.scatter(pm.age, pm.D, s=np.clip(pm.n * 3, 8, 90), color="#9aa39e", alpha=0.5, edgecolor="none",
               label="patient mean PA share (size = samples)")
    ax.plot(bm.age, bm.D, "s", color=INK, ms=9, label="observed mean, age bands <1 / 1-18 / 18-30 / 30+")
    ax.plot(ages, p2 / (s2 + p2), color="#14805f", lw=2.6, label="option 2: P*/(S*+P*)")
    ax.plot(ages, K.Kp(ages) / (K.Ks(ages) + K.Kp(ages)), color=INK2, lw=1.5, ls="--",
            label="K only, no competition: K_p/(K_s+K_p)")
    ax.axhline(0.5, color=INK2, lw=0.8)
    ax.set_xlabel("Age (years)", color=INK2)
    ax.set_ylabel("PA share  P / (S + P)", color=INK2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, 55)
    ax.set_title("PA share rises with age: data vs model", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_pa_share_option2.png"), dpi=150, facecolor=SURF)
    plt.close(fig)

    # ---------- copies of figures made by other scripts ----------
    root_results = os.path.join(ROOT, "results")
    copy(os.path.join(root_results, "data_overview", "age_overview_v2.png"), "fig1_age_overview.png")
    copy(os.path.join(RESULTS, "carrying_capacity", "K_by_age.png"), "fig2_K_by_age.png")
    sd = os.path.join(RESULTS, "simulations", "option2_full_rrefit")
    copy(os.path.join(sd, "timeseries.png"), "fig4_simulation_timeseries.png")
    copy(os.path.join(sd, "first_year.png"), "fig4b_simulation_first_year.png")
    copy(os.path.join(sd, "crossover_hist.png"), "fig4c_crossover_hist.png")
    copy(os.path.join(sd, "crossover_summary.csv"), "simulation_crossover_summary.csv")
    ex = os.path.join(RESULTS, "model_options", "transition", "explainer")
    # fig 6: confusion matrices with the poster parameters (always-PA baseline vs option 2)
    d = sets["all samples with PA or SA"]
    obs6 = (d.P > d.S).astype(int).to_numpy()
    s6, p6 = eq(d.age_years.to_numpy())
    preds = {"Always guess PA (the majority)": np.ones_like(obs6), "Option 2": (p6 > s6).astype(int)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURF)
    for ax, (name, pred) in zip(axes, preds.items()):
        mm = np.array([[np.sum((obs6 == 1) & (pred == 1)), np.sum((obs6 == 1) & (pred == 0))],
                       [np.sum((obs6 == 0) & (pred == 1)), np.sum((obs6 == 0) & (pred == 0))]])
        dm = dominance(obs6, pred)
        ax.imshow(mm, cmap="Greens", vmin=0, vmax=mm.sum())
        for i in range(2):
            for k in range(2):
                ax.text(k, i, f"{mm[i, k]}", ha="center", va="center", fontsize=14,
                        color="white" if mm[i, k] > mm.sum() * 0.45 else INK)
        ax.set_xticks([0, 1], ["model says PA", "model says SA"])
        ax.set_yticks([0, 1], ["observed PA > SA", "observed SA > PA"])
        ax.set_title(f"{name}\naccuracy {dm['accuracy']:.2f}, balanced accuracy {dm['balanced_accuracy']:.2f}",
                     loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_dominance_confusion.png"), dpi=150, facecolor=SURF)
    plt.close(fig)
    copy(os.path.join(ex, "spearman_patients.png"), "fig8_trend_patients.png")

    with pd.option_context("display.width", 220):
        print(pd.read_csv(os.path.join(OUT, "params_option2.csv")).to_string(index=False))
        print(dom.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(pd.concat(band_rows).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print(pd.DataFrame(tr).to_string(index=False))
        print(m.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(pd.DataFrame(tt).pivot_table(index=["age_class", "from"], columns="to", values="probability")
              .round(2).to_string())
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
