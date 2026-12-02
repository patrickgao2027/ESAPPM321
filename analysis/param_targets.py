"""
Parameter-estimation targets from the processed 16S data.

Run from the CF_Math folder:
    python analysis/param_targets.py

Reproduces:
  1. filtered CF sample set (counts per dataset)
  2. infection-state fractions by age (sample- and patient-weighted)
  3. log10(PA/SA) in co-infected samples
  4. Michigan state-transition matrix + pediatric patient sequences
  5. threshold sensitivity of the co-infection fraction
  6. PRJEB36034 daily series: PA by clinical status, day-to-day noise
  7. clinical-state effect and abundance-when-present
"""
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)

PROCESSED = Path("processed")
COMBINED = PROCESSED / "pa_sa_combined.csv"
DAILY = PROCESSED / "PRJEB36034" / "pa_sa_by_sample.csv"

THRESH = 0.01          # genus relative abundance counted as "present"
MIN_READS = 1000       # minimum bacterial reads per sample
AGE_BINS = [0, 1, 6, 12, 18, 25, 35, 100]
PA, SA = "pseudomonas_genus_rel", "staph_genus_rel"
MUHL = "Muhlebach2018_AREST_CF"


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_cf(thresh=THRESH):
    """Filtered CF samples with presence/absence state and age bin."""
    d = pd.read_csv(COMBINED)
    d = d[d.dataset != "PRJNA638906"]                    # no per-sample metadata
    d = d[~d.is_negative_control]
    d = d[(d.total_reads >= MIN_READS) | d.total_reads.isna()]  # Muhlebach has no reads
    cf = d[d.cf_status == "CF"].copy()

    # Muhlebach: 16S only reported for cultured organisms, so use culture instead
    m = (cf.dataset == MUHL).to_numpy()
    pa = np.where(m, cf.pa_culture_cfu_per_ml.fillna(0) > 0, cf[PA].fillna(0) > thresh)
    sa = np.where(m, cf.sa_culture_cfu_per_ml.fillna(0) > 0, cf[SA].fillna(0) > thresh)

    cf["pa"], cf["sa"] = pa, sa
    cf["state"] = np.select([pa & sa, pa, sa], ["both", "PA", "SA"], "none")
    cf["ageb"] = pd.cut(cf.age_years, AGE_BINS, right=False)
    return cf


def state_tables(cf):
    section("2. Infection state by age")
    s = pd.crosstab(cf.ageb, cf.state, normalize="index").round(2)
    s["n"] = cf.groupby("ageb", observed=True).size()
    s["patients"] = cf.groupby("ageb", observed=True).subject.nunique()
    print("Sample-weighted:\n", s)

    # patient-weighted: state fractions within each patient-age bin, then average
    w = (cf.groupby(["ageb", "subject"], observed=True).state
           .value_counts(normalize=True).unstack(fill_value=0)
           .groupby(level=0, observed=True).mean().round(2))
    print("\nPatient-weighted (use these as fitting targets):\n", w)

    print("\nBy dataset:\n",
          pd.crosstab(cf.dataset, cf.state, normalize="index").round(2))


def log_ratios(cf):
    section("3. log10(PA/SA) in co-infected samples (16S datasets only)")
    b = cf[(cf.state == "both") & (cf.dataset != MUHL)].copy()
    b["lr"] = np.log10(b[PA] / b[SA])

    g = b.groupby("ageb", observed=True).lr
    out = pd.DataFrame({
        "n": g.size(), "median": g.median(), "mean": g.mean(), "sd": g.std(),
        "q25": g.quantile(0.25), "q75": g.quantile(0.75),
        "patients": b.groupby("ageb", observed=True).subject.nunique(),
    }).round(2)
    print("By age:\n", out)

    pm = b.groupby(["dataset", "subject"]).lr.median()
    print("\nPatient-median log ratio by dataset:\n",
          pm.groupby(level=0).agg(["size", "median"]).round(2))

    print("\nMedian relative abundance when present:")
    nm = cf[cf.dataset != MUHL]
    for name, col in [("PA", PA), ("SA", SA)]:
        x = nm[nm[col] > THRESH]
        print(f"  {name}:", x.groupby("ageb", observed=True)[col].median().round(3).to_dict())


def transitions(cf):
    section("4. Michigan state transitions (consecutive samples)")
    mi = cf[cf.dataset == "PRJNA423040"].sort_values(["subject", "age_years"]).copy()
    mi["next"] = mi.groupby("subject").state.shift(-1)
    mi["gap"] = mi.groupby("subject").age_years.shift(-1) - mi.age_years
    t = mi.dropna(subset=["next"])

    print(f"{len(t)} pairs, median gap {t.gap.median():.2f} y "
          f"(IQR {t.gap.quantile(.25):.2f}-{t.gap.quantile(.75):.2f})")
    print("Counts:\n", pd.crosstab(t.state, t.next))
    print("Row-normalized:\n", pd.crosstab(t.state, t.next, normalize="index").round(2))

    span = mi.groupby("subject").age_years.agg(["min", "max"])
    peds = span[span["min"] < 18]
    print(f"\nFirst sampled <18: {len(peds)}; followed past 18: {(peds['max'] >= 18).sum()}")
    for s in peds.index:
        q = mi[mi.subject == s]
        print(f"  {s}: " + " ".join(f"{a:.0f}:{st}" for a, st in zip(q.age_years, q.state)))

    print("\nState by clinical state:\n",
          pd.crosstab(mi.clinical_state, mi.state, normalize="index").round(2))


def threshold_sensitivity():
    section("5. Co-infection fraction vs presence threshold")
    rows = {}
    for t in [0.001, 0.01, 0.05]:
        cf = load_cf(t)
        x = cf[cf.dataset != MUHL]
        rows[t] = (x.pa & x.sa).groupby(x.ageb, observed=True).mean()
    print(pd.DataFrame(rows).round(2))


def daily_series():
    section("6. PRJEB36034 daily series")
    e = pd.read_csv(DAILY)
    e = e[(e.is_blank != True) & (e.total_reads >= MIN_READS)]
    e = e[~e.host_subject_id.astype(str).str.startswith("nonCF")]
    e["lp"] = np.log10(e[PA] + 1e-3)

    print("Median PA share by status (S=stable, Tr=treatment, Ex=exacerbation):\n",
          e.groupby(["host_subject_id", "Patient_status_14d21d"])[PA]
           .median().unstack().round(2))

    rows = []
    for p, q in e.dropna(subset=["norm_day_num"]).sort_values("norm_day_num").groupby("host_subject_id"):
        one_day = q.norm_day_num.diff() == 1
        rows.append({
            "patient": p,
            "n": len(q),
            "sd_daily_dlog10PA": q.lp.diff()[one_day].std(),
            "lag1_autocorr": q.lp.autocorr(1),
            "n_1day_pairs": int(one_day.sum()),
            "n_SA_present": int((q[SA] > THRESH).sum()),
        })
    print("\nDay-to-day noise (use sd as observation error):\n",
          pd.DataFrame(rows).round(2).to_string(index=False))


def main():
    cf = load_cf()
    section("1. Filtered CF sample set")
    print(f"{len(cf)} samples")
    print(cf.dataset.value_counts().to_string())

    state_tables(cf)
    log_ratios(cf)
    transitions(cf)
    threshold_sensitivity()
    daily_series()


if __name__ == "__main__":
    main()
