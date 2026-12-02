#!/usr/bin/env bash
# Run the full 16S pipeline for every dataset whose download is complete.
#   bash processing/run_pipeline.sh            # process what's ready, then stop
#   bash processing/run_pipeline.sh --wait     # ...then keep checking every 5 min until all 4 are done
#   bash processing/run_pipeline.sh PRJEB36034 # just one dataset
# Every step leaves a .done marker or .rds checkpoint, so re-running resumes where it stopped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$ROOT/processed"; REF="$OUT/ref"
WAIT=0; ONLY=()
for a in "$@"; do [[ $a == --wait ]] && WAIT=1 || ONLY+=("$a"); done
ALL=(PRJNA638906 PRJEB36034 PRJNA423040 PRJNA1019921 PRJNA1080555 PRJNA594304 PRJNA1119982)
if [[ ${#ONLY[@]} -eq 0 ]]; then TODO=("${ALL[@]}"); else TODO=("${ONLY[@]}"); fi
THREADS=$(nproc)
log() { echo "$(date +%H:%M:%S) $*"; }

for tool in python Rscript cutadapt; do
  command -v $tool >/dev/null || { echo "missing $tool: run 'micromamba activate cf16s' first"; exit 1; }
done

# ---- SILVA 138.2 reference (once, md5-checked) ----
mkdir -p "$REF"
python - <<EOF
import hashlib, sys, urllib.request
from pathlib import Path
sys.path.insert(0, "$HERE")
from config import SILVA, SILVA_URL, REF
for name, md5 in SILVA.items():
    p = REF / name
    ok = p.exists() and hashlib.md5(p.read_bytes()).hexdigest() == md5
    if not ok:
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(SILVA_URL.format(name=name), p)
        if hashlib.md5(p.read_bytes()).hexdigest() != md5:
            sys.exit(f"md5 mismatch for {name}; delete it and re-run")
print("SILVA reference ready")
EOF

ready() { python -c "import sys; sys.path.insert(0,'$HERE'); from config import download_complete as d; sys.exit(0 if d('$1') else 1)"; }

process() {
  local acc=$1 d="$OUT/$1"
  log "=== $acc"
  python "$HERE/01_prep_reads.py" "$acc" --threads "$THREADS"
  if [[ ! -f "$d/.dada2.done" ]]; then Rscript "$HERE/02_dada2.R" "$d" "$REF"; fi
  python "$HERE/03_pa_sa_tables.py" "$acc"
  touch "$d/.all.done"
  log "=== $acc finished"
}

pending=("${TODO[@]}")
while :; do
  left=()
  for acc in "${pending[@]}"; do
    if [[ -f "$OUT/$acc/.all.done" ]]; then continue
    elif ready "$acc"; then process "$acc"
    else left+=("$acc")
    fi
  done
  pending=("${left[@]+"${left[@]}"}")
  if [[ ${#pending[@]} -eq 0 ]]; then log "all requested datasets processed"; break; fi
  if [[ $WAIT -eq 0 ]]; then log "download not finished for: ${pending[*]} (re-run later, or use --wait)"; break; fi
  log "waiting for download: ${pending[*]} (checking again in 5 min)"
  sleep 300
done
python "$HERE/03_pa_sa_tables.py" >/dev/null 2>&1 || true   # refresh combined table
log "combined table: $OUT/pa_sa_combined.csv"
