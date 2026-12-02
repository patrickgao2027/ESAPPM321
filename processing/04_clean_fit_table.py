"""
Step 4: build the model-ready tables from processed/pa_sa_combined.csv.
Same cleaning as notebooks/datapull.ipynb (cells 2-8), as a script.

Outputs (processed/clean/):
    pa_sa_fit.csv              samples used by every fit (sequenced, CF, enough reads)
    pa_sa_muhlebach_supp.csv   Muhlebach 2018 AREST CF culture-based rows (supplementary check only)

Usage (from the CF_Math folder, after processing/run_pipeline.sh):
    python processing/04_clean_fit_table.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent          # CF_Math/
RAW_PATH = ROOT / "processed" / "pa_sa_combined.csv"
OUT_DIR = ROOT / "processed" / "clean"

THRESH = 0.01        # genus relative abundance > THRESH counts as present
MIN_READS = 1000     # minimum filtered bacterial reads per sequenced sample
MUHL = "Muhlebach2018_AREST_CF"


def main():
    pd.set_option("display.width", 200)
    df = pd.read_csv(RAW_PATH, low_memory=False)
    print(f"{RAW_PATH.name}: {df.shape[0]} rows from {df.dataset.nunique()} datasets")

    # ---- drop rows that never belong in model data ----
    log = [("start", len(df))]
    df = df[df["dataset"] != "PRJNA638906"]                          # O'Connor: no CF status or ages
    log.append(("drop PRJNA638906", len(df)))
    df = df[~df["is_negative_control"].fillna(False).astype(bool)]   # blanks / reagent / mock controls
    log.append(("drop negative controls", len(df)))
    df = df[df["cf_status"] == "CF"]                                 # healthy, unmatched, unknown
    log.append(("keep cf_status == 'CF'", len(df)))
    is_muhl = df["dataset"] == MUHL                                  # no read counts: exempt from depth filter
    df = df[is_muhl | (df["total_reads"] >= MIN_READS)].copy()
    log.append((f"drop total_reads < {MIN_READS} or missing", len(df)))
    print(pd.DataFrame(log, columns=["step", "rows_left"]).to_string(index=False))

    # ---- abundance columns (genus level) ----
    is_muhl = df["dataset"] == MUHL
    rel = ["pa_species_rel", "sa_species_rel", "pseudomonas_genus_rel", "staph_genus_rel"]
    n_nan = int(df.loc[~is_muhl, rel].isna().sum().sum())
    n_out = int(((df[rel] < 0) | (df[rel] > 1)).sum().sum())
    if n_nan or n_out:
        print(f"WARNING: {n_nan} missing and {n_out} out-of-range abundances in sequenced rows")
    df["P"] = df["pseudomonas_genus_rel"]
    df["S"] = df["staph_genus_rel"]

    # ---- presence and infection state ----
    # sequenced: genus > THRESH; Muhlebach: culture CFU > 0 (16S only reported for cultured organisms)
    df["pa_present"] = np.where(is_muhl, df["pa_culture_cfu_per_ml"].fillna(0) > 0, df["P"] > THRESH)
    df["sa_present"] = np.where(is_muhl, df["sa_culture_cfu_per_ml"].fillna(0) > 0, df["S"] > THRESH)
    df["state"] = np.select([df["pa_present"] & df["sa_present"], df["pa_present"], df["sa_present"]],
                            ["both", "PA", "SA"], default="none")

    # ---- IDs, age bins, repeat samples, fit flag ----
    df["subject_id"] = df["dataset"] + "_" + df["subject"].astype(str)   # labels unique only within a dataset
    df["age_bin"] = pd.cut(df["age_years"], [0, 1, 6, 12, 18, 25, 35, 100], right=False)
    # same subject at the same age/day (sputum A/B pairs, throat + sputum at one visit, re-runs)
    key = ["subject_id", "age_years", "day"]
    df["n_same_timepoint"] = df.groupby(key, dropna=False)["run_accession"].transform("size")
    df["use_for_fit"] = ~is_muhl

    cols = ["dataset", "subject_id", "subject", "run_accession", "age_years", "age_bin", "day",
            "sample_type", "clinical_state", "total_reads", "P", "S",
            "pa_present", "sa_present", "state",
            "pa_species_rel", "sa_species_rel", "pa_culture_cfu_per_ml", "sa_culture_cfu_per_ml",
            "n_same_timepoint", "use_for_fit"]
    clean = (df.reindex(columns=cols).sort_values(["dataset", "subject_id", "age_years", "day"])
             .reset_index(drop=True))

    missing_age = clean["age_years"].isna()
    if missing_age.any():
        raise SystemExit(f"{int(missing_age.sum())} rows have no age, e.g. "
                         f"{clean.loc[missing_age, ['dataset', 'run_accession']].head(3).to_dict('records')}")
    assert clean["run_accession"].is_unique
    assert clean.loc[clean["use_for_fit"], ["P", "S"]].notna().all().all()

    print("\n" + clean.groupby("dataset").agg(
        samples=("run_accession", "size"), patients=("subject_id", "nunique"),
        age_min=("age_years", "min"), age_max=("age_years", "max")).round(2).to_string())
    print("\n" + pd.crosstab(clean["age_bin"], clean["state"], normalize="index").round(2).to_string())

    OUT_DIR.mkdir(exist_ok=True)
    clean[clean["use_for_fit"]].to_csv(OUT_DIR / "pa_sa_fit.csv", index=False)
    clean[~clean["use_for_fit"]].to_csv(OUT_DIR / "pa_sa_muhlebach_supp.csv", index=False)
    print(f"\nSaved {OUT_DIR / 'pa_sa_fit.csv'} ({int(clean.use_for_fit.sum())} rows) and pa_sa_muhlebach_supp.csv")


if __name__ == "__main__":
    main()
