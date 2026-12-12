"""
Download run lists, sample metadata and raw 16S FASTQ files from ENA/NCBI for each CF dataset
(PRJNA638906, PRJEB36034, PRJNA423040, PRJNA1019921, PRJNA1080555, PRJNA594304, PRJNA1119982),
plus clinical tables from paper supplements. Files are md5-checked; finished files are skipped on re-run.
Output: data/<PROJ>/metadata/ and data/<PROJ>/raw/.

Usage:
  python fetch_cf_data.py --metadata-only            # step 1: metadata only
  python fetch_cf_data.py --skip PRJNA1019921        # step 2: FASTQs for the smaller sets
  python fetch_cf_data.py --only PRJNA1019921        # step 3: the 22 GB infant set
"""
import argparse, csv, hashlib, io, time, zipfile
import urllib.request, urllib.error
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ENA_RUNS = ("https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}&result=read_run"
            "&fields=run_accession,sample_accession,secondary_sample_accession,sample_alias,sample_title,"
            "library_layout,instrument_model,read_count,base_count,fastq_bytes,fastq_md5,fastq_ftp&format=tsv")
ENA_XML = "https://www.ebi.ac.uk/ena/browser/api/xml/{acc}"
NCBI_BIOSAMPLE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=biosample&id={ids}"
EPMC_SUPP = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"

DATASETS = {
    "PRJNA638906":  {"attrs": "ncbi", "pmcid": None},           # supplement has no per-sample table
    "PRJEB36034":   {"attrs": "ena",  "pmcid": "PMC7311317"},
    "PRJNA423040":  {"attrs": "ncbi", "pmcid": None},
    "PRJNA1019921": {"attrs": "ncbi", "pmcid": "PMC11585651"},
    # found 2026-11-25 by sweeping CF BioSamples with an age attribute (stool runs excluded via
    # metadata/excluded_runs.txt)
    "PRJNA1080555": {"attrs": "ncbi", "pmcid": None},           # IMMProveCF: throat/sputum, 6-56 y, ETI trial
    "PRJNA594304":  {"attrs": "ncbi", "pmcid": None},           # sputum, 6-57 y, 59 patients
    "PRJNA1119982": {"attrs": "ncbi", "pmcid": None},           # OrkambiKIDS: throat/sputum, 5-12 y
}


# ---------------------------------------------------------------- HTTP helpers
def get(url, tries=4, timeout=120):
    """Download a URL and return its bytes, retrying with growing waits (3, 6, 12 s) on network errors."""
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cf-pa-sa-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == tries - 1:
                raise
            wait = 2 ** i * 3
            print(f"    retry {i+1} in {wait}s ({e})")
            time.sleep(wait)


# ---------------------------------------------------------------- parsers (pure, unit-tested)
def parse_runs_tsv(text):
    """Parse ENA's run report (one row per sequencing run); add lists of FASTQ URLs and their MD5 checksums."""
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    for r in rows:
        r["urls"] = ["https://" + u for u in r["fastq_ftp"].split(";") if u]
        r["md5s"] = [m for m in r["fastq_md5"].split(";") if m]
    return rows


def parse_ena_sample_xml(xml_bytes):
    """Flatten one ENA sample XML record into a dict (accession, alias, title, and every depositor attribute)."""
    root = ET.fromstring(xml_bytes)
    out = {}
    for s in root.iter("SAMPLE"):
        out["sample_accession"] = s.get("accession")
        out["sample_alias"] = s.get("alias")
        t = s.find("TITLE")
        out["sample_title"] = t.text if t is not None else ""
        for a in s.iter("SAMPLE_ATTRIBUTE"):
            tag, val = a.findtext("TAG"), a.findtext("VALUE")
            if tag and not tag.startswith("ENA-"):
                out[tag] = val
    return out


def parse_ncbi_biosamples(xml_bytes):
    """Flatten an NCBI BioSample XML batch into a list of dicts, one per sample."""
    root = ET.fromstring(xml_bytes)
    out = []
    for b in root.iter("BioSample"):
        o = {"sample_accession": b.get("accession")}
        for i in b.iter("Id"):
            if i.get("db_label") == "Sample name":
                o["sample_name"] = i.text
        for a in b.iter("Attribute"):
            o[a.get("attribute_name")] = a.text
        out.append(o)
    return out


def read_single_column_csv_sheet(xlsx_bytes):
    """Steinberg Supp Data 1 stores a whole CSV inside column A of one sheet."""
    raw = pd.read_excel(io.BytesIO(xlsx_bytes), header=None, dtype=str)
    text = "\n".join(raw.iloc[:, 0].dropna().tolist())
    return pd.read_csv(io.StringIO(text))


def md5sum(path, chunk=1 << 20):
    """MD5 checksum of a file, read in 1 MB chunks; used to confirm each download is complete and intact."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- metadata steps
def fetch_runs(acc, mdir):
    """Get the list of sequencing runs for a BioProject from ENA; save runs.tsv and return the parsed rows."""
    text = get(ENA_RUNS.format(acc=acc)).decode()
    (mdir / "runs.tsv").write_text(text, encoding="utf-8")
    rows = parse_runs_tsv(text)
    gb = sum(int(b or 0) for r in rows for b in r["fastq_bytes"].split(";")) / 1e9
    print(f"  {len(rows)} runs, {gb:.2f} GB of FASTQ")
    return rows


def fetch_attrs(acc, kind, rows, mdir):
    """
    Get the sample metadata (age, CF status, sample type, ...) for every sample in `rows`,
    from ENA (kind = "ena", one request per sample, 8 in parallel) or NCBI BioSample (batches of 150).
    Saves sample_attrs.csv and warns about any samples that could not be fetched.
    """
    samples = sorted({r["sample_accession"] for r in rows})
    recs = []
    if kind == "ena":
        def one(s):
            try:
                return parse_ena_sample_xml(get(ENA_XML.format(acc=s)))
            except Exception as e:  # keep going; the gap is visible in sample_attrs.csv
                return {"sample_accession": s, "fetch_error": str(e)}
        with ThreadPoolExecutor(8) as ex:
            futs = [ex.submit(one, s) for s in samples]
            for i, f in enumerate(as_completed(futs), 1):
                recs.append(f.result())
                if i % 100 == 0:
                    print(f"    {i}/{len(samples)} sample records")
    else:  # NCBI eutils: batches of 150, <=3 requests/s without an API key
        for i in range(0, len(samples), 150):
            recs += parse_ncbi_biosamples(get(NCBI_BIOSAMPLE.format(ids=",".join(samples[i:i+150]))))
            time.sleep(0.5)
    df = pd.DataFrame(recs)
    missing = set(samples) - set(df.get("sample_accession", []))
    failed = int(df["fetch_error"].notna().sum()) if "fetch_error" in df else 0
    if missing or failed:
        print(f"  WARNING: {len(missing)} samples not returned, {failed} lookups failed; re-run to retry")
    df.to_csv(mdir / "sample_attrs.csv", index=False)
    print(f"  {len(df)} sample records, {df.shape[1]} attribute columns")
    return df


def fetch_supplement(pmcid, sdir):
    """Download a paper's supplementary files from Europe PMC as a zip (opened in memory)."""
    sdir.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(get(EPMC_SUPP.format(pmcid=pmcid), timeout=600)))
    return z


def supp_PRJEB36034(z, sdir):
    """Raghuvanshi Data Set S1: Sheet 1 patients, Sheet 2 daily clinical log, Sheet 7 sample->day."""
    b = z.read("mSystems.00292-20-sd001.xlsx")
    (sdir / "DataSetS1.xlsx").write_bytes(b)
    x = pd.read_excel(io.BytesIO(b), sheet_name=None, header=0)
    names = list(x)
    patients = x[names[0]].iloc[:6, 1:12]                    # first block = 6 patients
    daily = x[names[1]].iloc[:, :9].dropna(subset=["Patient"])  # primary block only (cols A-I)
    samples = x[names[6]]
    patients.to_csv(sdir / "patients.csv", index=False)
    daily.to_csv(sdir / "daily_clinical_log.csv", index=False)
    samples.to_csv(sdir / "sample_to_day.csv", index=False)
    return samples, daily


def supp_PRJNA1019921(z, sdir):
    """Steinberg Supp Data 1: per-sample subject, CF/control, week, family-level abundances."""
    b = z.read("43856_2024_616_MOESM4_ESM.xlsx")
    (sdir / "SupplementaryData1.xlsx").write_bytes(b)
    d = read_single_column_csv_sheet(b)
    d.to_csv(sdir / "sample_metadata_family_abundance.csv", index=False)
    return d


def merge(acc, rows, attrs, mdir, extra=None):
    """
    Join run list + sample metadata (+ the paper's supplement for PRJEB36034 / PRJNA1019921, which
    holds the clinical information not deposited with the reads) into merged.csv, one row per run.
    Stops with an error if a join would duplicate runs.
    """
    runs = pd.DataFrame(rows).drop(columns=["urls", "md5s"])
    attrs = attrs.drop_duplicates("sample_accession")
    m = runs.merge(attrs, on="sample_accession", how="left", suffixes=("", "_attr"))
    if acc == "PRJEB36034" and extra is not None:
        samples, daily = extra
        s = samples.rename(columns={"Sample_ID": "sample_title", "# of reads": "paper_read_count"})
        m = m.merge(s[["sample_title", "paper_read_count"]], on="sample_title", how="left")
        daily = daily.rename(columns={"Patient": "deidentified_patient_number", "NormDay": "norm_day_clin"})
        m["norm_day_num"] = pd.to_numeric(m.get("norm_day"), errors="coerce")
        daily["norm_day_clin"] = pd.to_numeric(daily["norm_day_clin"], errors="coerce")
        # The published log lists CF318 day 140 twice (day 139 is missing). Collapse to one row per
        # patient-day so a merge can never duplicate a sequencing run; distinct values are joined with "; ".
        key = ["deidentified_patient_number", "norm_day_clin"]
        # Known typo: CF318 day 140 appears twice and day 139 is absent; days 137-142 are all
        # identical (stable, no therapy change), so the first copy is day 139.
        i = daily.index[(daily.deidentified_patient_number == "CF318") & (daily.norm_day_clin == 140)]
        if len(i) == 2 and not ((daily.deidentified_patient_number == "CF318") & (daily.norm_day_clin == 139)).any():
            daily.loc[i[0], "norm_day_clin"] = 139
            print("  note: relabeled duplicated CF318 day 140 row as day 139 (typo in Data Set S1)")
        n_dup = daily.duplicated(key).sum()
        if n_dup:
            print(f"  note: {n_dup} duplicated patient-day row(s) in the clinical log, collapsed")
            daily = daily.groupby(key, as_index=False).agg(
                lambda s: "; ".join(dict.fromkeys(s.dropna().astype(str))) or None)
        m = m.merge(daily, left_on=["deidentified_patient_number", "norm_day_num"],
                    right_on=["deidentified_patient_number", "norm_day_clin"], how="left")
        m["is_blank"] = m["sample_title"].str.contains("BLANK", case=False, na=False)
    if acc == "PRJNA1019921" and extra is not None:
        d = extra
        # SRA sample_number = subject uid, sample_order = visit; supplement uses "<uid>-<NN>"
        m["Subject"] = m["sample_number"].astype(str) + "-" + \
            pd.to_numeric(m["sample_order"], errors="coerce").astype("Int64").astype(str).str.zfill(2)
        m = m.merge(d, on="Subject", how="left")
        hit = m["CF"].notna().mean()
        print(f"  joined supplement to {hit:.0%} of runs" + ("" if hit > 0.8 else
              "  <-- low match rate: check the Subject ID format before relying on CF/week columns"))
    if len(m) != len(runs):
        raise RuntimeError(f"{acc}: merge produced {len(m)} rows for {len(runs)} runs (duplicate join keys)")
    m.to_csv(mdir / "merged.csv", index=False)
    print(f"  merged.csv: {m.shape[0]} rows x {m.shape[1]} cols (one per run)")


# ---------------------------------------------------------------- FASTQ download
def download_one(url, md5, dest):
    """
    Download one FASTQ to `dest` via a temporary .part file, check its MD5, then rename it.
    Returns "skip" if a correct copy already exists, "ok" on success, or "FAIL <reason>" after 4 tries.
    """
    if dest.exists() and md5sum(dest) == md5:
        return "skip"
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cf-pa-sa-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if md5sum(part) != md5:
                raise IOError("md5 mismatch")
            part.replace(dest)
            return "ok"
        except Exception as e:
            if attempt == 3:
                return f"FAIL {e}"
            time.sleep(5 * (attempt + 1))


def download_fastqs(rows, rdir, workers):
    """Download every FASTQ for these runs in parallel; failures are listed in FAILED.txt for a re-run."""
    rdir.mkdir(parents=True, exist_ok=True)
    jobs = [(u, m, rdir / u.rsplit("/", 1)[1]) for r in rows for u, m in zip(r["urls"], r["md5s"])]
    print(f"  {len(jobs)} files -> {rdir}")
    counts, fails = {"ok": 0, "skip": 0}, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(download_one, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res in counts:
                counts[res] += 1
            else:
                fails.append((futs[f][2].name, res))
            if i % 50 == 0 or i == len(jobs):
                print(f"    {i}/{len(jobs)}  new={counts['ok']} skipped={counts['skip']} failed={len(fails)}")
    if fails:
        (rdir / "FAILED.txt").write_text("\n".join(f"{n}\t{e}" for n, e in fails))
        print(f"  {len(fails)} failures listed in FAILED.txt; re-run to retry them")


# ---------------------------------------------------------------- main
def main():
    """For each BioProject: fetch run list and metadata, merge them, then (unless --metadata-only) the reads."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    ap.add_argument("--only", nargs="*", help="BioProjects to process")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--metadata-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads")
    a = ap.parse_args()

    todo = [p for p in (a.only or DATASETS) if p not in a.skip]
    for acc in todo:
        cfg = DATASETS[acc]
        print(f"\n=== {acc}")
        mdir = Path(a.out) / acc / "metadata"
        mdir.mkdir(parents=True, exist_ok=True)
        rows = fetch_runs(acc, mdir)
        attrs = fetch_attrs(acc, cfg["attrs"], rows, mdir)
        extra = None
        if cfg["pmcid"]:
            sdir = mdir / "supplement"
            z = fetch_supplement(cfg["pmcid"], sdir)
            extra = supp_PRJEB36034(z, sdir) if acc == "PRJEB36034" else supp_PRJNA1019921(z, sdir)
        merge(acc, rows, attrs, mdir, extra)
        if not a.metadata_only:
            # runs listed in metadata/excluded_runs.txt (e.g. stool samples) are never downloaded
            ex = mdir / "excluded_runs.txt"
            skip = ({ln.split()[0] for ln in ex.read_text().splitlines()
                     if ln.strip() and not ln.startswith("#")} if ex.exists() else set())
            if skip:
                print(f"  skipping {len(skip)} runs listed in excluded_runs.txt")
            download_fastqs([r for r in rows if r["run_accession"] not in skip],
                            Path(a.out) / acc / "raw", a.workers)
    print("\nDone.")


if __name__ == "__main__":
    main()
