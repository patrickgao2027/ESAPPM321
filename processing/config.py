"""
Per-dataset processing settings. Every value here comes from inspecting the real downloaded reads
(read structure, primer positions, quality by position); see the comments.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # CF_Math/
DATA = ROOT / "data"
OUT = ROOT / "processed"
REF = OUT / "ref"

SILVA = {
    "silva_nr99_v138.2_toGenus_trainset.fa.gz": "1764e2a36b4500ccb1c7d5261948a414",
    "silva_v138.2_assignSpecies.fa.gz": "62fd939bd1aa9832d2089847f9f0b87d",
}
SILVA_URL = "https://zenodo.org/records/14169026/files/{name}?download=1"

DATASETS = {
    # O'Connor 2021: pediatric BAL, V1-V2 27F/338R, MiSeq 2x250.
    # Each SRA file = mate block A then mate block B (pairs by position, verified); which block is
    # forward varies per file. ~10 nt linker precedes each primer. Quality >= Q36 to ~240 nt.
    # After trimming linker+primer reads are ~220 nt; amplicon ~290-330 nt -> 200+190 overlaps 60-100.
    "PRJNA638906": dict(
        prep="stacked_pairs", mode="paired",
        fwd_primer="AGAGTTTGATCMTGGCTCAG", rev_primer="TGCTGCCTCCCGTAGGAGT",
        truncLen=[200, 190], maxEE=[2, 2], minOverlap=12,
        is454=False, binned=False, tryRC=False, sample_type="BAL"),

    # Raghuvanshi 2020: adult daily sputum, V4 EMP protocol, single-end 151 nt, no primers in reads,
    # Q38 through 150 nt (99% of reads reach 150).
    "PRJEB36034": dict(
        prep="none", mode="single",
        truncLen=[145], maxEE=[2], minOverlap=None,
        is454=False, binned=False, tryRC=False, sample_type="sputum"),

    # Carmody 2018: sputum ages 6-54, V3-V5, Roche 454. Every read starts with 926R (reverse
    # orientation), so the primer is trimmed and taxonomy uses tryRC. ~10% of reads are <30 nt junk.
    # Post-primer quality: Q33 at 300, Q32 at 350, Q24 at 400; 77% of reads reach 350 nt.
    "PRJNA423040": dict(
        prep="trim_single", mode="single",
        fwd_primer="CCGTCAATTCMTTTRAGT", min_len=300,
        truncLen=[350], maxEE=[2], minOverlap=None,
        is454=True, binned=False, tryRC=True, sample_type="sputum"),

    # Steinberg 2024: infant nasal swabs, V3-V4. Actually NovaSeq (headers A00917/A01050) with
    # binned qualities {2,11,25,37}; reads pre-trimmed to 227/224 nt, primers already removed.
    # Amplicon ~425 nt -> ~25 nt overlap with no truncation, so truncLen = 0.
    "PRJNA1019921": dict(
        prep="none", mode="paired",
        truncLen=[0, 0], maxEE=[2, 2], minOverlap=12,
        is454=False, binned=True, tryRC=False, sample_type="nasal",
        # merged V3-V4 amplicons are 404-430 nt (read-weighted p5-p99); 1.8% of reads are <380 nt
        # off-target products, mostly unclassifiable below kingdom
        asv_len=[380, 440]),

    # ---- added 2026-11-25 (inspected 3 runs each from the archive) ----
    # IMMProveCF (Germany): throat swabs + sputum, ages 6-56, ~2-year follow-up on ETI. V4 515F/806R
    # (805R variant), MiSeq 2x251, primers present at the 5' end of both mates (R1 515F, R2 806R).
    # Reads are pre-trimmed (35-251 nt). Insert after primers ~253 nt, so 200 + 150 overlaps ~97.
    # R2 quality falls to Q26-33 by 250; R1 stays ~Q37. Stool + healthy runs excluded (metadata).
    "PRJNA1080555": dict(
        prep="trim_paired", mode="paired",
        fwd_primer="GTGYCAGCMGCCGCGGTAA", rev_primer="GGACTACHVGGGTWTCTAAT", min_len=150,
        truncLen=[200, 150], maxEE=[2, 2], minOverlap=12,
        is454=False, binned=False, tryRC=False, sample_type="throat/sputum"),

    # Michigan sputum cohort, ages 6-57, 59 patients. V4, MiSeq 2x250, primers already removed
    # (R1 starts TACG.AGG, R2 starts CCTGTT). R1 drops to Q14-26 at 220 in weaker runs, R2 to Q25 at
    # 200, so 200 + 150 (insert ~253, overlap ~97). Water/reagent blanks = negative controls;
    # 17 mock communities are dropped but NOT used as negatives (they contain Pseudomonas/Staph).
    "PRJNA594304": dict(
        prep="none", mode="paired",
        truncLen=[200, 150], maxEE=[2, 2], minOverlap=12,
        is454=False, binned=False, tryRC=False, sample_type="sputum"),

    # OrkambiKIDS (same lab and MiSeq runs as PRJNA1080555): throat swabs + sputum, ages 5-12,
    # 8 children, ~2 years each. Same V4 515F/806R design and settings. Stool runs excluded.
    "PRJNA1119982": dict(
        prep="trim_paired", mode="paired",
        fwd_primer="GTGYCAGCMGCCGCGGTAA", rev_primer="GGACTACHVGGGTWTCTAAT", min_len=150,
        truncLen=[200, 150], maxEE=[2, 2], minOverlap=12,
        is454=False, binned=False, tryRC=False, sample_type="throat/sputum"),
}


def excluded_runs(acc):
    """Runs listed in data/<ACC>/metadata/excluded_runs.txt (first column), e.g. broken at the archive."""
    f = DATA / acc / "metadata" / "excluded_runs.txt"
    if not f.exists():
        return set()
    return {ln.split()[0] for ln in f.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def run_files(acc):
    """{run: [fastq file names]} from the ENA manifest, minus excluded runs."""
    import csv
    skip = excluded_runs(acc)
    with open(DATA / acc / "metadata" / "runs.tsv", newline="") as f:
        return {r["run_accession"]: [u.rsplit("/", 1)[1] for u in r["fastq_ftp"].split(";") if u]
                for r in csv.DictReader(f, delimiter="\t") if r["run_accession"] not in skip}


def download_complete(acc):
    """True when every file of every non-excluded run is present and no download is in progress."""
    raw = DATA / acc / "raw"
    if not raw.exists():
        return False
    skip = excluded_runs(acc)
    for p in raw.glob("*.part"):
        if p.name.split("_")[0].split(".")[0] not in skip:
            return False                      # a non-excluded file is still downloading
    failed = raw / "FAILED.txt"
    if failed.exists():
        bad = {ln.split("\t")[0].split("_")[0].split(".")[0] for ln in failed.read_text().splitlines() if ln.strip()}
        if bad - skip:
            return False                      # failures that are not excluded: re-run the download
    return all((raw / n).exists() for files in run_files(acc).values() for n in files)
