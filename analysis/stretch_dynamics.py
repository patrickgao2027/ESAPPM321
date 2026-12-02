"""
More descriptive analyses of within-patient dynamics (all samples, per patient).

1. Variogram: how different are two samples from the same patient as a function of the time
   between them?  gamma(h) = 0.5 * mean[(x(t+h) - x(t))^2] over all same-patient pairs whose
   gap falls in bin h. Compared with the same quantity for pairs from DIFFERENT patients
   (the ceiling). Flat at a level below the ceiling = noise around a stable patient level;
   rising with lag = a real time scale.
2. State transitions: probability of moving between PA / SA / both / none from one sample to
   the next, per age class.
3. Clinical state: within-patient shift of P and S during exacerbation / treatment / recovery
   relative to that patient's baseline/stable samples (PRJEB36034 and PRJNA423040, which
   record it).
4. S vs P inside co-infected patients: are the visits where P is higher the visits where S is
   lower? (Spearman correlation of patient-centred S and P.)

Outputs (results/figures/dynamics/): dynamics.png, variogram.csv, transitions.csv,
clinical_state.csv, sp_correlation.csv

Usage (from the CF_Math folder):
    python analysis/stretch_dynamics.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from fit_utils import RESULTS, SUBJECT_KEY, load_data  # noqa: E402

OUT = os.path.join(RESULTS, "figures", "dynamics")
COL = {"P": "#2a78d6", "S": "#eb6834"}
INK2, GRID, SURF = "#52514e", "#e6e5e0", "#fcfcfb"
CLASSES = ["infant (<1)", "child (1-18)", "adult (18+)"]
STATES = ["PA", "SA", "both", "none"]
BINS = [0, 1.5, 3.5, 7.5, 14.5, 30.5, 60.5, 120.5, 240.5, 480.5, 1000, 4000]   # days
BIN_LABELS = ["1", "2-3", "4-7", "8-14", "15-30", "31-60", "61-120", "121-240", "241-480", "481-1000", ">1000"]


def age_class(a):
    return np.where(a < 1, CLASSES[0], np.where(a < 18, CLASSES[1], CLASSES[2]))


def variogram(df):
    rows = []
    for cls in CLASSES:
        sub = df[df.age_class == cls]
        for sp in ("P", "S"):
            dt, sq = [], []
            for _k, g in sub.groupby(SUBJECT_KEY):
                if len(g) < 2:
                    continue
                t, x = g.age_years.to_numpy() * 365.25, g[sp].to_numpy()
                i, j = np.triu_indices(len(t), 1)
                dt.append(np.abs(t[j] - t[i]))
                sq.append((x[j] - x[i]) ** 2)
            if not dt:
                continue
            dt, sq = np.concatenate(dt), np.concatenate(sq)
            idx = np.digitize(dt, BINS) - 1
            ceiling = sub[sp].var(ddof=1)        # = 0.5 E[(x_a - x_b)^2] for random pairs
            for b, lab in enumerate(BIN_LABELS):
                m = idx == b
                if m.sum() >= 10:
                    rows.append({"age_class": cls, "species": sp, "lag_days": lab, "lag_mid": np.median(dt[m]),
                                 "n_pairs": int(m.sum()), "semivariance": 0.5 * sq[m].mean(),
                                 "ceiling_all_samples": ceiling,
                                 "share_of_ceiling": 0.5 * sq[m].mean() / ceiling})
    return pd.DataFrame(rows)


def transitions(df):
    rows = []
    for _k, g in df.groupby(SUBJECT_KEY):
        s, a, t = g.state.to_numpy(), g.age_class.to_numpy(), g.age_years.to_numpy()
        for i in range(len(g) - 1):
            rows.append({"age_class": a[i], "from": s[i], "to": s[i + 1], "gap_days": (t[i + 1] - t[i]) * 365.25})
    tr = pd.DataFrame(rows)
    out = []
    for cls in CLASSES:
        q = tr[tr.age_class == cls]
        ct = pd.crosstab(q["from"], q["to"]).reindex(index=STATES, columns=STATES, fill_value=0)
        for f in STATES:
            tot = ct.loc[f].sum()
            for to in STATES:
                out.append({"age_class": cls, "from": f, "to": to, "n": int(ct.loc[f, to]), "row_total": int(tot),
                            "prob": ct.loc[f, to] / tot if tot else np.nan,
                            "median_gap_days": q.gap_days.median()})
    return pd.DataFrame(out)


def clinical(df):
    rows = []
    for ds in ("PRJEB36034", "PRJNA423040"):
        d = df[(df.dataset == ds) & df.clinical_state.notna()].copy()
        ref = "stable" if ds == "PRJEB36034" else "baseline"
        for sp in ("P", "S"):
            base = d[d.clinical_state == ref].groupby("subject")[sp].mean()
            d["dev"] = d[sp] - d.subject.map(base)
            for st in d.clinical_state.unique():
                if st == ref:
                    continue
                # one value per patient: mean deviation in that state
                pv = d[(d.clinical_state == st) & d.dev.notna()].groupby("subject").dev.mean()
                if len(pv) < 3:
                    continue
                w = stats.wilcoxon(pv) if (pv != 0).sum() >= 3 else None
                rows.append({"dataset": ds, "species": sp, "state_vs_" + "reference": f"{st} vs {ref}",
                             "n_patients": len(pv), "mean_shift": pv.mean(), "median_shift": pv.median(),
                             "pct_patients_up": 100 * (pv > 0).mean(), "wilcoxon_p": w.pvalue if w else np.nan})
    return pd.DataFrame(rows)


def sp_corr(df):
    rows, pooled = [], []
    for k, g in df.groupby(SUBJECT_KEY):
        g = g[g.state == "both"]
        if len(g) < 4:
            continue
        s, p = g.S - g.S.mean(), g.P - g.P.mean()
        rho = stats.spearmanr(g.S, g.P)[0] if np.ptp(g.S) > 0 and np.ptp(g.P) > 0 else np.nan
        cls = age_class(np.array([g.age_years.iloc[0]]))[0]
        rows.append({"dataset": k[0], "subject": k[1], "age_class": cls, "n": len(g), "spearman": rho})
        pooled.append(pd.DataFrame({"S_c": s, "P_c": p, "age_class": cls}))
    return pd.DataFrame(rows), pd.concat(pooled)


def style(ax):
    ax.set_facecolor(SURF)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    df = load_data()
    df["age_class"] = age_class(df.age_years.to_numpy())
    os.makedirs(OUT, exist_ok=True)
    vg, tr, cl = variogram(df), transitions(df), clinical(df)
    sc, pooled = sp_corr(df)
    for name, t in (("variogram", vg), ("transitions", tr), ("clinical_state", cl), ("sp_correlation", sc)):
        t.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(vg[["age_class", "species", "lag_days", "n_pairs", "share_of_ceiling"]].to_string(index=False,
              float_format=lambda x: f"{x:.2f}"))
        for cls in CLASSES:
            print("\n", cls)
            print(tr[tr.age_class == cls].pivot(index="from", columns="to", values="prob").reindex(STATES)[STATES]
                  .round(2).to_string())
        print("\n", cl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("\n", sc.groupby("age_class").spearman.describe().round(2).to_string())
        for cls in CLASSES:
            q = pooled[pooled.age_class == cls]
            if len(q) > 5:
                r = stats.spearmanr(q.S_c, q.P_c)
                print(f"pooled centred S vs P, {cls}: rho = {r[0]:.2f}, p = {r[1]:.2g}, n = {len(q)}")

    # ---------- figure ----------
    fig = plt.figure(figsize=(17, 13), facecolor=SURF)
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.28)
    for j, cls in enumerate(CLASSES):           # row 1: variograms
        ax = fig.add_subplot(gs[0, j])
        style(ax)
        for sp in ("P", "S"):
            q = vg[(vg.age_class == cls) & (vg.species == sp)]
            if q.empty:
                continue
            ax.plot(q.lag_mid, q.semivariance, "-o", color=COL[sp], ms=4, label=f"{sp}, same patient")
            ax.axhline(q.ceiling_all_samples.iloc[0], color=COL[sp], ls="--", lw=1, label=f"{sp}, any two samples")
        ax.set_xscale("log")
        ax.set_title(f"Variogram, {cls}", loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("Days between the two samples", color=INK2)
        ax.set_ylabel("Semivariance", color=INK2)
        ax.legend(frameon=False, fontsize=7.5)
    for j, cls in enumerate(CLASSES):           # row 2: transition matrices
        ax = fig.add_subplot(gs[1, j])
        m = tr[tr.age_class == cls].pivot(index="from", columns="to", values="prob").reindex(STATES)[STATES]
        n = tr[tr.age_class == cls].pivot(index="from", columns="to", values="row_total").reindex(STATES)[STATES]
        ax.imshow(m.to_numpy(dtype=float), cmap="Greys", vmin=0, vmax=1)
        for a in range(4):
            for b in range(4):
                v = m.iloc[a, b]
                if np.isfinite(v):
                    ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if v > 0.55 else "#111")
        ax.set_xticks(range(4), STATES)
        ax.set_yticks(range(4), [f"{s} (n={int(n.loc[s].iloc[0])})" for s in STATES])
        ax.set_xlabel("Next sample", color=INK2)
        ax.set_title(f"State transitions, {cls}", loc="left", fontweight="bold", fontsize=10)
    ax = fig.add_subplot(gs[2, 0:2])            # row 3: clinical state shifts
    style(ax)
    lab = [f"{r.dataset[:9]} {r.species}: {r.state_vs_reference}" for r in cl.itertuples()]
    y = np.arange(len(cl))
    ax.barh(y, cl.mean_shift, color=[COL[s] for s in cl.species], alpha=0.85)
    for yi, r in zip(y, cl.itertuples()):
        ax.text(r.mean_shift + (0.004 if r.mean_shift >= 0 else -0.004), yi,
                f"p={r.wilcoxon_p:.2g}, n={r.n_patients}", va="center", ha="left" if r.mean_shift >= 0 else "right",
                fontsize=8, color=INK2)
    ax.set_yticks(y, lab, fontsize=8)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Mean within-patient shift in relative abundance vs the patient's own baseline", color=INK2)
    ax.set_title("Clinical state: exacerbation / treatment / recovery vs baseline", loc="left", fontweight="bold",
                 fontsize=10)
    xl = np.abs(cl.mean_shift).max() * 1.8
    ax.set_xlim(-xl, xl)
    ax = fig.add_subplot(gs[2, 2])              # S vs P centred
    style(ax)
    for cls, mk in zip(CLASSES, ("o", "s", "^")):
        q = pooled[pooled.age_class == cls]
        ax.scatter(q.P_c, q.S_c, s=10, alpha=0.5, marker=mk, label=cls, color="#555" if cls == CLASSES[2] else "#aaa")
    ax.axhline(0, color=GRID)
    ax.axvline(0, color=GRID)
    ax.set_xlabel("P − patient mean", color=INK2)
    ax.set_ylabel("S − patient mean", color=INK2)
    ax.set_title("Co-infected visits: S vs P within patient", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "dynamics.png"), dpi=115, facecolor=SURF, bbox_inches="tight")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
