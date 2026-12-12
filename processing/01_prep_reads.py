"""
Step 1: trim primers with cutadapt so reads are ready for DADA2; writes processed/<ACC>/manifest.tsv
and params.json. The read layout (stacked pairs, single, paired, or none) is set per dataset in config.py.

Usage: python 01_prep_reads.py <ACC> [--threads N]
"""
import argparse, csv, gzip, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, OUT, DATASETS, run_files, excluded_runs  # noqa: E402

# IUPAC degenerate-base codes used in primer sequences, as regular-expression character classes.
DEG = {'M': '[AC]', 'R': '[AG]', 'Y': '[CT]', 'W': '[AT]', 'S': '[CG]', 'K': '[GT]', 'N': '.',
       'V': '[ACG]', 'H': '[ACT]', 'D': '[AGT]', 'B': '[CGT]'}


def primer_regex(p):
    """Turn a primer sequence with degenerate bases (e.g. "GTGYCAGC") into a regex that matches any variant."""
    return re.compile(''.join(DEG.get(c, c) for c in p))


def read_fastq(path):
    """Stream a gzipped FASTQ file, yielding (header, sequence, quality) for each read (4 lines per read)."""
    with gzip.open(path, "rt") as h:
        while True:
            hd = h.readline()
            if not hd:
                return
            s, _, q = h.readline().rstrip(), h.readline(), h.readline().rstrip()
            yield hd, s, q


def split_stacked(src, dst_f, dst_r, fwd_primer, run):
    """Write forward/reverse mates from a file holding block A then block B. Returns (n_pairs, fwd_block)."""
    # pass 1: count reads (streaming, so memory stays flat no matter how many run in parallel)
    n = sum(1 for _ in read_fastq(src))
    if n % 2:
        raise ValueError(f"{src.name}: odd number of reads ({n}); not a stacked pair file")
    half = n // 2
    rx = primer_regex(fwd_primer)
    probe = min(500, half)
    # pass 2: write block A and block B to temporaries, counting forward-primer hits at the start of each
    tmp_a, tmp_b = Path(str(dst_f) + ".A.gz"), Path(str(dst_f) + ".B.gz")
    hits = [0, 0]
    with gzip.open(tmp_a, "wt", compresslevel=1) as fa, gzip.open(tmp_b, "wt", compresslevel=1) as fb:
        for i, (_, s, q) in enumerate(read_fastq(src)):
            blk = 0 if i < half else 1
            j = i if blk == 0 else i - half
            if j < probe and rx.search(s[:45]):
                hits[blk] += 1
            (fa if blk == 0 else fb).write(f"@x\n{s}\n+\n{q}\n")
    if max(hits) < 0.5 * probe:
        tmp_a.unlink(); tmp_b.unlink()
        raise ValueError(f"{src.name}: forward primer not found in either block ({hits[0]}, {hits[1]} of {probe})")
    fwd, rev = (tmp_a, tmp_b) if hits[0] >= hits[1] else (tmp_b, tmp_a)
    # pass 3: pair by position and give mates a shared ID (cutadapt checks that mate names match)
    with gzip.open(dst_f, "wt", compresslevel=3) as fo, gzip.open(dst_r, "wt", compresslevel=3) as ro:
        for i, ((_, s1, q1), (_, s2, q2)) in enumerate(zip(read_fastq(fwd), read_fastq(rev)), 1):
            fo.write(f"@{run}.{i}/1\n{s1}\n+\n{q1}\n")
            ro.write(f"@{run}.{i}/2\n{s2}\n+\n{q2}\n")
    tmp_a.unlink(); tmp_b.unlink()
    return half, ("A" if fwd == tmp_a else "B")


def cutadapt(args, log):
    """Run the cutadapt primer-trimming tool with these arguments; save its report to `log`, stop on error."""
    r = subprocess.run(["cutadapt", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"cutadapt failed: {r.stderr[-800:]}")
    Path(log).write_text(r.stdout + r.stderr)


def runs_for(acc):
    """The runs to process for a dataset (excluded_runs.txt entries, e.g. stool samples, are left out)."""
    skip = excluded_runs(acc)
    if skip:
        print(f"[{acc}] excluding {len(skip)} runs listed in excluded_runs.txt")
    return list(run_files(acc))


def main():
    """Prepare every run of one dataset with the method set in config.py, then write the DADA2 manifest."""
    ap = argparse.ArgumentParser()
    ap.add_argument("acc", choices=DATASETS)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    cfg, acc = DATASETS[a.acc], a.acc
    raw, out = DATA / acc / "raw", OUT / acc
    reads = out / "reads"
    reads.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(cfg, indent=1))
    done = out / ".prep.done"
    if done.exists():
        print(f"[{acc}] prep already done")
        return

    runs = runs_for(acc)
    rows = []
    if cfg["prep"] == "stacked_pairs":
        def one(run):
            f_out, r_out = reads / f"{run}_R1.fq.gz", reads / f"{run}_R2.fq.gz"
            if f_out.exists() and r_out.exists():
                return run, f_out, r_out, "skip"
            tmp_f, tmp_r = reads / f"{run}_split_R1.fq.gz", reads / f"{run}_split_R2.fq.gz"
            n, blk = split_stacked(raw / f"{run}.fastq.gz", tmp_f, tmp_r, cfg["fwd_primer"], run)
            cutadapt(["-g", cfg["fwd_primer"], "-G", cfg["rev_primer"], "--discard-untrimmed", "-j", "1",
                      "-o", str(f_out) + ".tmp.gz", "-p", str(r_out) + ".tmp.gz", str(tmp_f), str(tmp_r)],
                     reads / f"{run}.cutadapt.log")
            os.replace(str(f_out) + ".tmp.gz", f_out)
            os.replace(str(r_out) + ".tmp.gz", r_out)
            tmp_f.unlink(); tmp_r.unlink()
            return run, f_out, r_out, f"{n} pairs, forward block {blk}"
        with ThreadPoolExecutor(a.threads) as ex:
            for i, (run, f, r, msg) in enumerate(ex.map(one, runs), 1):
                rows.append((run, f, r))
                if i % 20 == 0 or i == len(runs):
                    print(f"[{acc}] split+trim {i}/{len(runs)}  ({run}: {msg})")

    elif cfg["prep"] == "trim_single":
        def one(run):
            o = reads / f"{run}.fq.gz"
            if not o.exists():
                # paired runs used single-end (cfg read="R1") are stored as <run>_1.fastq.gz
                src = raw / (f"{run}_1.fastq.gz" if cfg.get("read") == "R1" else f"{run}.fastq.gz")
                extra = ["-a", cfg["adapter"]] if cfg.get("adapter") else []   # 3' adapter (dimers)
                cutadapt(["-g", cfg["fwd_primer"], *extra, "--discard-untrimmed", "-m", str(cfg["min_len"]),
                          "-j", "1", "-o", str(o) + ".tmp.gz", str(src)],
                         reads / f"{run}.cutadapt.log")
                os.replace(str(o) + ".tmp.gz", o)
            return run, o, ""
        with ThreadPoolExecutor(a.threads) as ex:
            for i, row in enumerate(ex.map(one, runs), 1):
                rows.append(row)
                if i % 50 == 0 or i == len(runs):
                    print(f"[{acc}] trim {i}/{len(runs)}")

    elif cfg["prep"] == "trim_paired":
        # standard paired files with the primer at the 5' end of each mate: trim both, keep pairs
        # where both primers were found and both mates are still >= min_len
        def one(run):
            f_out, r_out = reads / f"{run}_R1.fq.gz", reads / f"{run}_R2.fq.gz"
            if not (f_out.exists() and r_out.exists()):
                cutadapt(["-g", cfg["fwd_primer"], "-G", cfg["rev_primer"], "--discard-untrimmed",
                          "-m", str(cfg["min_len"]), "-j", "1",
                          "-o", str(f_out) + ".tmp.gz", "-p", str(r_out) + ".tmp.gz",
                          str(raw / f"{run}_1.fastq.gz"), str(raw / f"{run}_2.fastq.gz")],
                         reads / f"{run}.cutadapt.log")
                os.replace(str(f_out) + ".tmp.gz", f_out)
                os.replace(str(r_out) + ".tmp.gz", r_out)
            return run, f_out, r_out
        with ThreadPoolExecutor(a.threads) as ex:
            for i, row in enumerate(ex.map(one, runs), 1):
                rows.append(row)
                if i % 50 == 0 or i == len(runs):
                    print(f"[{acc}] trim {i}/{len(runs)}")

    else:  # reads used as downloaded
        for run in runs:
            if cfg["mode"] == "paired":
                rows.append((run, raw / f"{run}_1.fastq.gz", raw / f"{run}_2.fastq.gz"))
            else:
                rows.append((run, raw / f"{run}.fastq.gz", ""))

    missing = [r for r in rows if not Path(r[1]).exists() or (r[2] and not Path(r[2]).exists())]
    if missing:
        raise SystemExit(f"[{acc}] {len(missing)} input files missing, e.g. {missing[0]}")
    with open(out / "manifest.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sample", "fwd", "rev"])
        w.writerows((r, str(fw), str(rv)) for r, fw, rv in rows)
    done.touch()
    print(f"[{acc}] manifest.tsv: {len(rows)} samples")


if __name__ == "__main__":
    main()
