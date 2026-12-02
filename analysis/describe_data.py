"""
Descriptive figures for processed/clean/pa_sa_fit.csv (the data every fit uses).

Saves PNGs to results/figures/data_description/:
    01_samples_by_state.png        samples per dataset, split by infection state
    02_abundance_distribution.png  how much PA / SA there is when present (log scale)
    03_sampling_per_patient.png    samples per patient and follow-up length, by dataset
    04_age_distribution.png        patient age at sampling, by dataset
    05_peak_vs_sample_count.png    per-patient peak vs number of samples (the K input)
    06_single_species_stretches.png  single-species trajectories (the r input)
    07_coinfected_scatter.png      PA vs SA in co-infected samples (the alpha input)

Usage (from the CF_Math folder):
    python analysis/describe_data.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # CF_Math/
sys.path.insert(0, os.path.join(ROOT, "model"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fit_utils import K_JSON, RESULTS, SUBJECT_KEY, load_data, single_species_stretches  # noqa: E402

OUT = os.path.join(RESULTS, "figures", "data_description")

# Colors: first three categorical slots of the reference palette (validated all-pairs),
# neutral gray for "none". Text stays in ink colors, never the series color.
C = {"PA": "#2a78d6", "SA": "#eb6834", "both": "#1baf7a", "none": "#b4b2ab"}
NEUTRAL = "#7a7973"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STATE_ORDER = ["PA", "SA", "both", "none"]
STATE_LABEL = {"PA": "PA only", "SA": "SA only", "both": "Co-infected", "none": "Neither"}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


def load_K():
    if os.path.exists(K_JSON):
        with open(K_JSON) as f:
            return json.load(f)
    return None


# ---------------- 1. Samples by state ----------------
def fig_samples_by_state(df):
    datasets = sorted(df["dataset"].unique())
    counts = df.groupby(["dataset", "state"]).size().unstack(fill_value=0)
    patients = df.groupby("dataset")["subject"].nunique()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(datasets))
    left = np.zeros(len(datasets))
    for st in STATE_ORDER:
        vals = counts.reindex(datasets)[st].to_numpy() if st in counts else np.zeros(len(datasets))
        ax.barh(y, vals, left=left, height=0.55, color=C[st], edgecolor="#fcfcfb",
                linewidth=2, label=STATE_LABEL[st])
        left += vals
    for i, ds in enumerate(datasets):
        ax.text(left[i] + 12, i, f"{int(left[i])} samples · {patients[ds]} patients",
                va="center", fontsize=9, color=INK2)
    ax.set_yticks(y, datasets)
    ax.invert_yaxis()                                   # same top-to-bottom order as other figures
    ax.set_xlim(0, left.max() * 1.35)
    ax.set_xlabel("Samples")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1)
    fig.suptitle("Samples per dataset, by infection state", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK, y=1.06)
    save(fig, "01_samples_by_state.png")


# ---------------- 2. Abundance distribution ----------------
def fig_abundance(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    bins = np.linspace(-2, 0, 33)          # "present" means >= 1% abundance
    for ax, (sp, col) in zip(axes, (("PA", "P"), ("SA", "S"))):
        for st, style in ((sp, "fill"), ("both", "step")):
            v = df.loc[df["state"] == st, col]
            v = v[v > 0]
            if style == "fill":
                ax.hist(np.log10(v), bins=bins, color=C[st], alpha=0.85,
                        edgecolor="#fcfcfb", linewidth=1, label=f"{STATE_LABEL[st]} (n={len(v)})")
            else:
                ax.hist(np.log10(v), bins=bins, histtype="step", color=C[st], linewidth=2,
                        label=f"{STATE_LABEL[st]} (n={len(v)})")
        ax.set_xticks(np.log10([0.01, 0.03, 0.1, 0.3, 1]), ["0.01", "0.03", "0.1", "0.3", "1"])
        ax.set_xlabel(f"{sp} relative abundance (log scale)")
        ax.set_ylabel("Samples")
        ax.set_title(f"{sp} abundance when present")
        ax.legend(loc="upper left")
    fig.suptitle("Abundance when present (a species counts as present at >= 1%)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK, y=1.04)
    save(fig, "02_abundance_distribution.png")


# ---------------- 3. Sampling per patient ----------------
def fig_sampling(df):
    g = df.groupby(SUBJECT_KEY)
    per = g.size().rename("n").to_frame()
    per["span"] = (g["age_years"].max() - g["age_years"].min())
    per = per.reset_index()
    datasets = sorted(per["dataset"].unique())
    fig, axes = plt.subplots(2, len(datasets), figsize=(11, 5.4))
    for j, ds in enumerate(datasets):
        p = per[per["dataset"] == ds]
        a = axes[0, j]
        a.hist(p["n"], bins=np.logspace(0, np.log10(per["n"].max() + 1), 20), color=NEUTRAL,
               edgecolor="#fcfcfb", linewidth=1)
        a.set_xscale("log")
        a.set_title(f"{ds}  ({len(p)} patients)", fontsize=10)
        a.set_xlabel("Samples per patient")
        a.text(0.97, 0.92, f"median {p['n'].median():.0f}", transform=a.transAxes, ha="right",
               fontsize=9, color=INK2)
        b = axes[1, j]
        b.hist(p["span"], bins=20, color=NEUTRAL, edgecolor="#fcfcfb", linewidth=1)
        b.set_xlabel("Follow-up span (years)")
        b.text(0.97, 0.92, f"median {p['span'].median():.2f} y", transform=b.transAxes, ha="right",
               fontsize=9, color=INK2)
    axes[0, 0].set_ylabel("Patients")
    axes[1, 0].set_ylabel("Patients")
    fig.suptitle("Sampling depth and follow-up differ a lot between datasets", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "03_sampling_per_patient.png")


# ---------------- 4. Age distribution ----------------
def fig_age(df):
    datasets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(11, 3.2))
    for a, ds in zip(axes, datasets):
        v = df.loc[df["dataset"] == ds, "age_years"]
        a.hist(v, bins=25, color=NEUTRAL, edgecolor="#fcfcfb", linewidth=1)
        a.set_title(f"{ds}   ages {v.min():.1f}–{v.max():.1f} y", fontsize=10)
        a.set_xlabel("Age at sampling (years)")
    axes[0].set_ylabel("Samples")
    fig.suptitle("The datasets cover different age ranges (note each panel's own x-axis)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "04_age_distribution.png")


# ---------------- 5. Peak vs sample count ----------------
def fig_peak_vs_n(df, K):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (sp, col, kkey) in zip(axes, (("PA", "P", "K_p"), ("SA", "S", "K_s"))):
        s = df[df["state"] == sp].groupby(SUBJECT_KEY)[col]
        n, peak = s.size(), s.max()
        jitter = np.exp(np.random.default_rng(0).normal(0, 0.06, len(n)))
        ax.scatter(n * jitter, peak, s=40, color=C[sp], edgecolor="#fcfcfb", linewidth=1.5,
                   alpha=0.9, zorder=3)
        if K:
            ax.axhline(K[kkey], color=INK2, linewidth=1, linestyle="--", zorder=2)
            ax.text(0.99, K[kkey], f"{kkey} = {K[kkey]:.2f}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=9, color=INK2, zorder=4,
                    bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.5))
        ax.set_xscale("log")
        ax.set_xlabel(f"{sp}-only samples per patient (log scale)")
        ax.set_title(f"{sp}: peak vs number of samples ({len(n)} patients)", fontsize=11)
        ax.set_ylim(-0.02, 1.05)
    axes[0].set_ylabel("Patient's peak abundance")
    fig.suptitle("More samples, higher peak: K partly reflects sampling depth", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK, y=1.03)
    save(fig, "05_peak_vs_sample_count.png")


# ---------------- 6. Single-species stretches ----------------
def fig_stretches(df, K):
    """Start vs end value of each stretch: growth would put points above the diagonal."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (sp, kkey) in zip(axes, (("PA", "K_p"), ("SA", "K_s"))):
        st = [s for s in single_species_stretches(df, sp) if np.ptp(s["t"]) > 0]
        start = np.array([s["N"][0] for s in st])
        end = np.array([s["N"][-1] for s in st])
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, zorder=1)
        ax.text(0.97, 0.93, "no change", rotation=45, ha="right", va="top", fontsize=9, color=INK2)
        if K:
            ax.axhline(K[kkey], color=GRID, linewidth=1.5, linestyle="--", zorder=1)
            ax.axvline(K[kkey], color=GRID, linewidth=1.5, linestyle="--", zorder=1)
            ax.text(K[kkey] - 0.01, 1.0, f"{kkey} = {K[kkey]:.2f}", fontsize=9, color=INK2,
                    ha="right", va="top", zorder=4,
                    bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.5))
        ax.scatter(start, end, s=40, color=C[sp], edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
        up = np.mean(end > start)
        ax.set_title(f"{sp}-only stretches ({len(st)}): {up:.0%} end higher", fontsize=11)
        ax.set_xlabel("Abundance at stretch start")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Abundance at stretch end")
    fig.suptitle("Single-species stretches: start vs end (growth = above the diagonal)", x=0.01,
                 ha="left", fontsize=12, fontweight="bold", color=INK, y=1.0)
    save(fig, "06_single_species_stretches.png")


# ---------------- 7. Co-infected scatter ----------------
def fig_coinfected(df, K):
    b = df[df["state"] == "both"]
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.scatter(b["P"], b["S"], s=26, color=C["both"], edgecolor="#fcfcfb", linewidth=1, alpha=0.85)
    ax.plot([0, 1], [1, 0], color=GRID, linewidth=1)
    ax.text(0.52, 0.5, "P + S = 1", color=INK2, fontsize=9, rotation=-42)
    if K:
        ax.axvline(K["K_p"], color=INK2, linewidth=1, linestyle="--")
        ax.axhline(K["K_s"], color=INK2, linewidth=1, linestyle="--")
        ax.text(K["K_p"] + 0.01, 0.98, f"K_p = {K['K_p']:.2f}", fontsize=9, color=INK2, va="top")
        ax.text(0.98, K["K_s"] + 0.01, f"K_s = {K['K_s']:.2f}", fontsize=9, color=INK2, ha="right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("PA relative abundance")
    ax.set_ylabel("SA relative abundance")
    ax.set_title(f"Co-infected samples (n={len(b)}, {b.groupby(SUBJECT_KEY).ngroups} patients)",
                 fontsize=11)
    save(fig, "07_coinfected_scatter.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    K = load_K()
    print(f"Writing figures to {OUT}")
    fig_samples_by_state(df)
    fig_abundance(df)
    fig_sampling(df)
    fig_age(df)
    fig_peak_vs_n(df, K)
    fig_stretches(df, K)
    fig_coinfected(df, K)


if __name__ == "__main__":
    main()
