"""
Step 3: per-sample PA / SA relative abundance, joined to metadata, then one combined table.

Per dataset  -> processed/<ACC>/pa_sa_by_sample.csv   (every run, all metadata columns kept)
All datasets -> processed/pa_sa_combined.csv           (harmonized columns, one row per sample)

Denominator (total_reads): bacterial ASVs only (no chloroplast / mitochondria / unclassified kingdom),
within the expected amplicon length where config sets asv_len. raw_reads keeps the unfiltered count.
Contaminants are removed using the negative controls where deposited (PRJEB36034, PRJNA1019921):
decontam-style prevalence test plus an abundance rule; flagged ASVs are listed in contaminants.csv.

Two levels are reported because short reads cannot always resolve species:
  *_species_rel   ASVs whose exact-match species label is ONLY P. aeruginosa / ONLY the S. aureus
                  complex (ambiguous multi-species labels are excluded)
  *_genus_rel     all Pseudomonas / Staphylococcus ASVs
Measured resolution (fraction of genus reads that are species-resolvable) differs by 16S region:
  V1-V2 (PRJNA638906) resolves S. aureus well; V4 (PRJEB36034) and V3-V5 (PRJNA423040) resolve
  neither species. So species columns are near zero in some datasets by design: use genus level
  across datasets. In CF, genus Pseudomonas is predominantly P. aeruginosa; genus Staphylococcus
  also includes coagulase-negative staph (notably S. epidermidis in nasal samples).

Usage: python 03_pa_sa_tables.py [ACC ...]      (no args: every dataset with finished DADA2 output)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, OUT, DATASETS  # noqa: E402


def negative_control_runs(acc):
    """Runs the depositors labelled as negative controls / extraction blanks."""
    m = pd.read_csv(DATA / acc / "metadata" / "merged.csv", low_memory=False)
    if acc == "PRJEB36034":
        return set(m.run_accession[m.get("is_blank", pd.Series(False, index=m.index)).fillna(False).astype(bool)])
    if acc == "PRJNA1019921":
        return set(m.run_accession[m.isolation_source.eq("Negative control")])
    if acc == "PRJNA594304":           # water + reagent blanks (mock communities are NOT negatives)
        return set(m.run_accession[m.env_medium.isin(["water", "laboratory reagents"])])
    return set()


def ages_from_visits(subject, age_int, dates):
    """Sample-level age (years) when only whole-year ages are reported, using exact visit dates.
    Per subject, the age at the first visit a0 must satisfy floor(a0 + t_i) == age_i at every visit
    (t_i = years since first visit); take the middle of that feasible interval. If no a0 fits every
    visit (an enrolment age repeated for > 1 year, or inconsistent entries such as 7, 7, 6), use the
    median of age_i - t_i, + 0.5: the best single fit, within a year of every reported age."""
    df = pd.DataFrame({"s": subject.values, "a": pd.to_numeric(age_int, errors="coerce").values,
                       "d": pd.to_datetime(dates, errors="coerce").values}, index=subject.index)
    out = pd.Series(np.nan, index=subject.index)
    for _, g in df.groupby("s"):
        g = g.dropna(subset=["a", "d"])
        if g.empty:
            continue
        t = (g.d - g.d.min()).dt.days / 365.25
        lo, hi = (g.a - t).max(), (g.a + 1 - t).min()
        a0 = (lo + hi) / 2 if lo < hi else (g.a - t).median() + 0.5
        out[g.index] = a0 + t
    return out


def log_hyper_upper(a, n_c, K, N):
    """log P(X >= a), X ~ Hypergeometric(N total, K present, n_c drawn) = one-sided Fisher exact test."""
    lc = lambda n, k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    terms = [lc(K, x) + lc(N - K, n_c - x) - lc(N, n_c) for x in range(a, min(K, n_c) + 1)]
    mx = max(terms)
    return mx + math.log(sum(math.exp(t - mx) for t in terms))


def find_contaminants(long, neg, threshold=0.1):
    """Flag contaminant ASVs using the negative controls. Two complementary rules:
      prevalence  present in a larger share of controls than of samples, one-sided Fisher p < 0.1
                  (decontam prevalence method, Davis et al. 2018, default threshold)
      abundance   present in >= half the controls AND a larger mean relative abundance in controls than
                  in samples. Catches contaminants found in nearly every sample (e.g. Ralstonia, a kit
                  reagent contaminant), which the prevalence test cannot flag because they are ubiquitous.
                  (decontam's frequency method would need DNA concentrations, which were not deposited.)"""
    long = long[long["count"] > 0]
    is_neg = long["sample"].isin(neg)
    n_c = long.loc[is_neg, "sample"].nunique()
    n_s = long.loc[~is_neg, "sample"].nunique()
    if n_c == 0:
        return pd.DataFrame(columns=["asv"])
    pres = long[["sample", "asv"]].drop_duplicates()
    a = pres[pres["sample"].isin(neg)].groupby("asv").size()
    b = pres[~pres["sample"].isin(neg)].groupby("asv").size()
    rel = long.assign(rel=long["count"] / long.groupby("sample")["count"].transform("sum"))
    mean_c = rel[is_neg].groupby("asv")["rel"].sum() / n_c          # mean over ALL controls (absent = 0)
    mean_s = rel[~is_neg].groupby("asv")["rel"].sum() / n_s
    rows = []
    for asv, ac in a.items():
        bc = int(b.get(asv, 0))
        p = 1.0
        if ac / n_c > bc / max(n_s, 1):
            p = math.exp(log_hyper_upper(int(ac), n_c, int(ac) + bc, n_c + n_s))
        mc, ms = float(mean_c.get(asv, 0)), float(mean_s.get(asv, 0))
        by_prev = p < threshold
        by_abund = ac >= n_c / 2 and mc > ms
        if by_prev or by_abund:
            rule = "prevalence+abundance" if by_prev and by_abund else ("prevalence" if by_prev else "abundance")
            rows.append((asv, rule, int(ac), n_c, bc, n_s, p, mc, ms))
    return pd.DataFrame(rows, columns=["asv", "rule", "in_controls", "n_controls", "in_samples", "n_samples",
                                       "p_value", "mean_rel_controls", "mean_rel_samples"])


def abundance(acc):
    d = OUT / acc
    tax = pd.read_csv(d / "asv_taxonomy.csv", index_col="asv")
    long_f = d / "asv_counts_long.csv.gz"
    if long_f.exists():                       # sample, asv, count (non-zero only)
        long = pd.read_csv(long_f)
    else:                                     # older wide output: samples x ASVs
        wide = pd.read_csv(d / "asv_counts.csv", index_col="sample")
        long = wide.rename_axis(columns="asv").stack().rename("count").reset_index()
        long = long[long["count"] > 0]
    raw_total = long.groupby("sample")["count"].sum()
    # Denominator = bacterial reads only: Kingdom Bacteria with an assigned phylum, minus chloroplasts and
    # mitochondria (plant / human organelle 16S), and within the expected amplicon length where set in
    # config (removes off-target PCR products). Same filters the infant-set authors applied.
    keep = (tax.Kingdom.eq("Bacteria") & tax.Phylum.notna() &
            tax.Order.ne("Chloroplast") & tax.Family.ne("Mitochondria"))
    win = DATASETS[acc].get("asv_len")
    if win:
        keep &= tax.sequence.str.len().between(win[0], win[1])
    # Remove contaminants identified from the negative controls (datasets that deposited controls);
    # see find_contaminants. The flagged list is written to contaminants.csv for inspection.
    neg = negative_control_runs(acc)
    cont = find_contaminants(long[long.asv.isin(keep.index[keep])], neg) if neg else pd.DataFrame(columns=["asv"])
    if len(cont):
        cont = cont.join(tax[["Genus", "Species"]], on="asv")
        cont.to_csv(d / "contaminants.csv", index=False)
        keep &= ~tax.index.isin(cont.asv)
    long = long[long.asv.isin(keep.index[keep])]
    total = long.groupby("sample")["count"].sum().reindex(raw_total.index, fill_value=0)
    print(f"[{acc}] denominator keeps {total.sum() / raw_total.sum():.1%} of reads (bacterial"
          f"{', %s-%s nt' % tuple(win) if win else ''}"
          f"{', minus %d contaminant ASVs from %d negative controls' % (len(cont), len(neg)) if neg else ''})")
    genus = tax["Genus"].fillna("")
    species = tax["Species"].fillna("")
    # addSpecies(allowMultiple=TRUE) gives "a/b/c" when a sequence matches several species exactly.
    # Count a read as PA / SA only when EVERY species in its label belongs to the target group, so an
    # ambiguous label such as "aureus/epidermidis/..." is NOT counted as S. aureus.
    #   PA group: aeruginosa only.   SA group: S. aureus complex (aureus + argenteus, schweitzeri,
    #   simiae: near-identical relatives that are rare in people). "phage" entries are ignored.
    def only(labels, allowed, required):
        def ok(s):
            parts = {x for x in s.split("/") if x and x != "phage"}
            return bool(parts) and required in parts and parts <= allowed
        return labels.map(ok)
    sel = {
        "pa_species": (genus == "Pseudomonas") & only(species, {"aeruginosa"}, "aeruginosa"),
        "sa_species": (genus == "Staphylococcus") &
                      only(species, {"aureus", "argenteus", "schweitzeri", "simiae"}, "aureus"),
        "pseudomonas_genus": genus == "Pseudomonas",
        "staph_genus": genus == "Staphylococcus",
    }
    ab = pd.DataFrame({"raw_reads": raw_total, "total_reads": total})
    for k, m in sel.items():
        hit = long[long["asv"].isin(m.index[m.values])]
        ab[f"{k}_reads"] = hit.groupby("sample")["count"].sum().reindex(total.index, fill_value=0)
        ab[f"{k}_rel"] = ab[f"{k}_reads"] / total.where(total > 0)
    ab.index.name = "run_accession"
    return ab


def per_dataset(acc):
    ab = abundance(acc)
    meta = pd.read_csv(DATA / acc / "metadata" / "merged.csv", low_memory=False)
    track = pd.read_csv(OUT / acc / "read_tracking.csv").rename(columns={"sample": "run_accession"})
    m = meta.merge(track, on="run_accession", how="left").merge(ab, on="run_accession", how="left")
    m.to_csv(OUT / acc / "pa_sa_by_sample.csv", index=False)
    n = m.total_reads.notna().sum()
    print(f"[{acc}] {n} samples with ASV counts; PA species detected in "
          f"{(m.pa_species_reads > 0).sum()}, SA species in {(m.sa_species_reads > 0).sum()}")
    return m


# ---- harmonize to one schema ---------------------------------------------------------------------
COLS = ["dataset", "run_accession", "subject", "age_years", "day", "sample_type", "cf_status",
        "clinical_state", "is_negative_control", "total_reads",
        "pa_species_rel", "sa_species_rel", "pseudomonas_genus_rel", "staph_genus_rel"]


def harmonize(acc, m):
    h = pd.DataFrame({"dataset": acc, "run_accession": m.run_accession,
                      "sample_type": DATASETS[acc]["sample_type"]})
    for c in ["total_reads", "pa_species_rel", "sa_species_rel", "pseudomonas_genus_rel", "staph_genus_rel"]:
        h[c] = m[c]
    if acc == "PRJNA638906":           # no public clinical key: age / CF status unknown
        h["subject"] = m.sample_alias
        h["cf_status"] = "unknown"
        h["is_negative_control"] = False
    elif acc == "PRJEB36034":
        pts = pd.read_csv(DATA / acc / "metadata" / "supplement" / "patients.csv")
        age0 = dict(zip(pts.Patient, pd.to_numeric(pts.Age, errors="coerce")))
        h["subject"] = m.deidentified_patient_number
        h["day"] = pd.to_numeric(m.norm_day, errors="coerce")
        # paper reports one age per patient (at enrolment); add study day for sample-level age
        h["age_years"] = m.deidentified_patient_number.map(age0) + \
            pd.to_numeric(m.norm_day, errors="coerce") / 365.25
        h["clinical_state"] = m.Patient_status_14d21d.map({"S": "stable", "Ex": "exacerbation", "Tr": "treatment"})
        h["is_negative_control"] = m.is_blank.fillna(False).astype(bool) | \
            ~m.sample_title.fillna("").str.contains("sputum")
        h["cf_status"] = m.deidentified_patient_number.map(lambda s: "nonCF" if s == "nonCF1" else "CF")
        h.loc[h.is_negative_control, ["cf_status", "subject"]] = ["control", None]
    elif acc == "PRJNA423040":
        h["subject"] = m.isolate.astype(str)
        h["age_years"] = pd.to_numeric(m.host_age, errors="coerce")
        h["cf_status"] = "CF"
        h["clinical_state"] = m.host_clinical_state.map(
            {"B": "baseline", "E": "exacerbation", "T": "treatment", "R": "recovery"})
        h["is_negative_control"] = False
    elif acc == "PRJNA1019921":
        h["subject"] = m.uid.astype("Int64").astype(str).where(m.uid.notna(), m.sample_number.astype(str))
        h["day"] = pd.to_numeric(m.ns_week, errors="coerce") * 7
        h["age_years"] = pd.to_numeric(m.ns_week, errors="coerce") * 7 / 365.25
        h["cf_status"] = m.CF.map({"CF": "CF", "Controls": "nonCF"}).fillna("unmatched")
        h["is_negative_control"] = m.isolation_source.eq("Negative control")
    elif acc == "PRJNA1080555":        # IMMProveCF: whole-year age at each visit + exact dates
        h["subject"] = m.isolate.astype(str)
        h["age_years"] = ages_from_visits(m.isolate, m.age, m.collection_date)
        h["day"] = (pd.to_datetime(m.collection_date, errors="coerce")
                    - pd.to_datetime(m.collection_date, errors="coerce").groupby(m.isolate).transform("min")).dt.days
        h["sample_type"] = m.tissue.str.lower()
        h["clinical_state"] = m.treatment.map({"none, baseline": "baseline", "Elex/Tez/Iva": "ETI"})
        h["cf_status"] = np.where(m.disease.eq("Cystic fibrosis"), "CF", "nonCF")
        h["is_negative_control"] = False
    elif acc == "PRJNA1119982":        # OrkambiKIDS: enrolment age + exact visit dates
        h["subject"] = m.host_subject_id.astype(str)
        h["age_years"] = ages_from_visits(m.host_subject_id, m.host_age, m.collection_date)
        h["day"] = (pd.to_datetime(m.collection_date, errors="coerce")
                    - pd.to_datetime(m.collection_date, errors="coerce").groupby(m.host_subject_id).transform("min")).dt.days
        h["sample_type"] = m.host_tissue_sampled.str.lower()
        h["clinical_state"] = "LUM/IVA"
        h["cf_status"] = "CF"
        h["is_negative_control"] = False
    elif acc == "PRJNA594304":         # decimal ages; non-human rows are blanks or mock communities
        human = m.host.eq("Homo sapiens")
        h["subject"] = pd.to_numeric(m.host_subject_id, errors="coerce").astype("Int64").astype(str).where(human)
        h["age_years"] = pd.to_numeric(m.host_age.astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")
        # 10 "human" rows have no subject, age or date (aliases like C1GD3): unusable -> "unknown"
        h["cf_status"] = np.select([~human, m.host_subject_id.isna()], ["control", "unknown"], "CF")
        h["is_negative_control"] = ~human
    return h.reindex(columns=COLS)


def muhlebach():
    """AREST CF BAL (Muhlebach 2018 S12): already summarized by the authors, genus level + culture."""
    f = DATA / "ppat.1006798.s012.xlsx"
    if not f.exists():
        return None
    x = pd.read_excel(f, header=22)
    x = x[x.SampleID.astype(str).str.match(r"^[A-Z]\.\d")]
    num = lambda s: pd.to_numeric(s.astype(str).replace("ND", "0"), errors="coerce")
    # Cultured_* is blank where the organism was not cultured (culture-negative -> 0 CFU).
    # *_in_16S is only reported for cultured organisms: "ND" = cultured but absent from 16S (-> 0),
    # blank = not reported (left missing; it is NOT evidence of absence).
    h = pd.DataFrame({
        "dataset": "Muhlebach2018_AREST_CF", "run_accession": x.SampleID,
        "subject": x.SampleID.str.replace(r"[A-Z]$", "", regex=True),
        "age_years": pd.to_numeric(x.Age, errors="coerce"), "sample_type": "BAL", "cf_status": "CF",
        "is_negative_control": False,
        "pseudomonas_genus_rel": num(x.Pseudomonas_in_16S),
        "staph_genus_rel": num(x.Staphylococcus_in_16S),
        "pa_culture_cfu_per_ml": pd.to_numeric(x.Cultured_Pseudomonas, errors="coerce").fillna(0),
        "sa_culture_cfu_per_ml": pd.to_numeric(x.Cultured_Staphylococcus, errors="coerce").fillna(0),
    })
    return h


def main():
    accs = sys.argv[1:] or [a for a in DATASETS if (OUT / a / ".dada2.done").exists()]
    for acc in accs:
        per_dataset(acc)
    parts = [harmonize(a, pd.read_csv(OUT / a / "pa_sa_by_sample.csv", low_memory=False))
             for a in DATASETS if (OUT / a / "pa_sa_by_sample.csv").exists()]
    mu = muhlebach()
    if mu is not None:
        parts.append(mu)
    if parts:
        comb = pd.concat(parts, ignore_index=True)
        comb.to_csv(OUT / "pa_sa_combined.csv", index=False)
        print(f"pa_sa_combined.csv: {len(comb)} rows from {comb.dataset.nunique()} datasets "
              f"({', '.join(comb.dataset.unique())})")


if __name__ == "__main__":
    main()
