"""Build the Typst appendix (programs + data) and leave it at docs/appendix/appendix.typ.

Program listings are read straight from the source files at compile time (Typst read()),
so the PDF shows exactly what is on disk. Compile with the project folder as --root.
"""
import os
import sys

import pandas as pd

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "docs", "appendix")
os.makedirs(OUT, exist_ok=True)

LANG = {".py": "python", ".R": "r", ".sh": "bash"}

# (part, stage title, label, files); each file is (path, run command or None, description in Typst markup)
STAGES = [
    (1, "Model and shared helpers", "app-model", [
        ("model/baseline_model.py", None,
         "The competitive Lotka–Volterra equations, their four fixed points, and the Jacobian eigenvalues "
         "used to classify each fixed point. Every later program uses these functions."),
        ("model/fit_utils.py", None,
         "Loads the data table, extracts the patient trajectories used for fitting, and sets the data and "
         "results locations."),
        ("growth_rates/fit_growth_rates.py", None,
         "Included because `fit_linear_K_age.py` imports its search bounds for $r$ and its logistic-curve "
         "formula. Its own stretch-based estimate of $r$ was not used (see its header)."),
    ]),
    (1, "Parameter estimation", "app-fit", [
        ("carrying_capacity/find_K_by_age.py", "python carrying_capacity/find_K_by_age.py --edges 1 18 30",
         "Estimates the carrying capacities $K_s (t)$ and $K_p (t)$ as straight lines in age, fitted to each "
         "patient's peak abundance in single-species samples."),
        ("age_groups/fit_linear_K_age.py", "python age_groups/fit_linear_K_age.py",
         "Building blocks of the age-dependent model used by the programs below: $K(t)$, simulation along a "
         "patient's sample ages, the coexistence point, the least-squares loss, and the largest $alpha$ values "
         "that keep the coexistence point positive."),
        ("age_groups/refit_r_coinfected.py", "python age_groups/refit_r_coinfected.py",
         "Fits $r_s$, $r_p$, $alpha_(s p)$ and $alpha_(p s)$ together by constrained least squares (SLSQP, "
         "seven starting points) on the co-infected patient trajectories, with $K(t)$ fixed."),
    ]),
    (1, "Model analysis: stability, simulation and PA share", "app-analysis", [
        ("analysis/stability_by_age.py", "python analysis/stability_by_age.py",
         "Fixed points and Jacobian eigenvalues at fixed ages (Table Y), settling times, and the ages where "
         "$K_s = K_p$, $S^* = P^*$ and $S^* = 0$."),
        ("analysis/simulate_trajectories.py",
         "python analysis/simulate_trajectories.py --option 2 --r-source coinfected",
         "Simulates the fitted model forward from 78 initial conditions at several starting ages; reports the "
         "SA-to-PA crossover age and the time to reach equilibrium."),
        ("analysis/pa_share_by_band.py", "python analysis/pa_share_by_band.py",
         "Observed and predicted PA share $P slash (S + P)$ in each age band, with and without competition "
         "(Table Z)."),
    ]),
    (2, "Data pipeline: raw sequencing reads to the model table", "app-pipeline", [
        ("data_prep/fetch_cf_data.py", "python data_prep/fetch_cf_data.py",
         "Downloads the run lists, sample metadata and FASTQ read files for each BioProject from ENA/NCBI, "
         "plus the paper supplements that hold clinical data not deposited with the reads. Every download "
         "is checked against its MD5 checksum."),
        ("processing/config.py", None,
         "Settings for each dataset (read layout, primers, amplicon length) and shared paths, used by the "
         "other pipeline steps."),
        ("processing/01_prep_reads.py", "python processing/01_prep_reads.py <ACC>",
         "Run once per dataset (`<ACC>` is its BioProject accession). Removes the PCR primers from the reads (cutadapt) and writes the file list that DADA2 reads."),
        ("processing/02_dada2.R", "Rscript processing/02_dada2.R processed/<ACC> processed/ref",
         "Quality filtering, error-model denoising and chimera removal with DADA2, giving exact amplicon "
         "sequence variants (ASVs) per sample, then genus and species assignment against SILVA 138.2."),
        ("processing/03_pa_sa_tables.py", "python processing/03_pa_sa_tables.py",
         "Computes each sample's relative abundance of _Pseudomonas_ and _Staphylococcus_ (target reads "
         "divided by bacterial reads, after removing contaminants found in negative controls), joins it to "
         "the metadata, and puts all datasets into one common table."),
        ("processing/04_clean_fit_table.py", "python processing/04_clean_fit_table.py",
         "Keeps CF samples with at least 1,000 reads, defines presence (abundance $> 0.01$) and the infection "
         "state (SA, PA, both, none), and writes `pa_sa_fit.csv`."),
        ("processing/05_average_duplicates.py", "python processing/05_average_duplicates.py",
         "Averages samples taken from the same patient at the same age into one sample, giving the table "
         "used for every result, `pa_sa_fit_dupavg.csv`."),
    ]),
    (2, "Figures", "app-figures", [
        ("analysis/poster_option2.py", "python analysis/poster_option2.py",
         "Dominance accuracy (balanced accuracy), the Spearman trend test, $R^2$ on individual trajectories, "
         "and the equilibrium, PA-share and confusion-matrix figures."),
        ("analysis/poster_simulation.py", "python analysis/poster_simulation.py",
         "Figure of the simulated trajectories settling onto the moving equilibrium."),
        ("analysis/poster_phase_portrait.py", "python analysis/poster_phase_portrait.py",
         "Phase portraits with $K$ frozen at several ages: flow field, nullclines and coexistence point."),
    ]),
]

PARTS = {
    1: ("Part 1: Model and parameter fitting",
        "The model equations, the parameter fits, and the analysis of the fitted model. "
        "Every parameter value and every table in the results section comes from these programs."),
    2: ("Part 2: Supporting code (data processing and figures)",
        "Programs that turn the raw sequencing reads into the data table, and programs that draw the "
        "figures. They involve no parameter fitting and are included for completeness. "
        "`poster_option2.py` also computes the dominance accuracy, Spearman trend and $R^2$ values."),
}

COLUMNS = [
    ("dataset", "BioProject accession of the study"),
    ("subject_id, subject", "patient ID (`subject_id` is unique across studies)"),
    ("run_accession", "sequencing run accession (one per sample)"),
    ("age_years", "patient age at sampling, in years (the model's time variable $t$)"),
    ("age_bin", "age class used for summaries"),
    ("day", "study day, or days since the patient's first visit, where available"),
    ("sample_type", "sputum, throat swab or nasal swab"),
    ("clinical_state", "clinical status at sampling, where reported"),
    ("total_reads", "bacterial reads in the sample (the denominator of the abundances)"),
    ("P, S", "relative abundance of _Pseudomonas_ and _Staphylococcus_ (0–1)"),
    ("pa_present, sa_present", "abundance above 0.01"),
    ("state", "SA, PA, both or none"),
    ("pa_species_rel, sa_species_rel", "species-level abundance (not used: short reads rarely resolve species)"),
    ("n_same_timepoint", "number of samples averaged into this row"),
    ("pa/sa_culture_cfu_per_ml, use_for_fit", "only used for the separate culture dataset (empty / true here)"),
]

STUDY = {
    "PRJNA1019921": "Steinberg et al. (2024)", "PRJNA423040": "Carmody et al. (2018)",
    "PRJEB36034": "Raghuvanshi et al. (2020)", "PRJNA1080555": "Knoll et al. (2025)",
    "PRJNA594304": "Caverly et al. (2021)", "PRJNA1119982": "Knoll et al. (2026)",
}


def s(x):
    """A Typst string literal."""
    return '"' + str(x).replace("\\", "\\\\").replace('"', '\\"') + '"'


def cell(x):
    """A table cell holding plain text (no markup interpretation)."""
    return "[#" + s(x) + "]"


PREAMBLE = r"""// Appendix: programs and data. Compile from the project folder:
//   quarto typst compile --root . docs/appendix/appendix.typ docs/appendix/appendix.pdf
#set document(title: "Appendix: programs and data")
#set page(paper: "us-letter", margin: 1in,
  numbering: (n, ..) => "A-" + str(n), number-align: center)
#set text(font: "New Computer Modern", size: 12pt)
#set par(justify: true, spacing: 1.2em)
#show raw: set text(font: "DejaVu Sans Mono")
#set heading(numbering: (..n) => {
  let a = n.pos()
  if a.len() >= 2 { "A." + a.slice(1).map(str).join(".") }
})
#show heading.where(level: 1): set heading(numbering: none)
#show heading: set block(above: 1.4em, below: 0.8em)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 5pt, y: 3.5pt))

// Program listing: line numbers, light frame, wrapped long lines.
#let listing(path, lang) = block(width: 100%, inset: 6pt, stroke: 0.5pt + luma(190), radius: 2pt,
  breakable: true, {
    set text(size: 7.5pt)
    set par(justify: false)
    // One block per source line, indented, so wrapped text stays indented past the line number.
    show raw.line: it => block(spacing: 0.42em, breakable: false, pad(left: 3em, {
      place(dx: -3em, box(width: 2.2em, align(right, text(fill: luma(140), size: 6.5pt, str(it.number)))))
      box(height: 0.75em)   // strut, so empty lines keep their height
      it.body
    }))
    show linebreak: none
    raw(read(path), lang: lang, block: true)
  })
"""


def main():
    df = pd.read_csv(os.path.join(ROOT, "processed", "clean", "pa_sa_fit_dupavg.csv"))
    n_pat = df.groupby(["dataset", "subject"]).ngroups
    L = [PREAMBLE,
         "= Appendix: programs and data", "",
         "#outline(title: [Contents of the appendix], depth: 3, indent: auto)",
         "#pagebreak()", "",
         "== How to reproduce the results", "",
         "The programs are in two parts. Part 1 holds the model and the parameter fitting; Part 2 holds the supporting code for data processing and figures. Within each part they are listed in the order they run. Each one starts with a short header saying what "
         "it does, where its output goes, and how to run it; every function has a docstring. The Part 1 and figure programs are run from the project folder with two environment variables that select the "
         "data table and the results folder:", "",
         "```bash\nexport CF_DATA=processed/clean/pa_sa_fit_dupavg.csv\nexport CF_RESULTS=results/dupavg\n```", "",
         "`fit_linear_K_age.py` and `refit_r_coinfected.py` read each other's output, so they run in this "
         "order: `fit_linear_K_age.py --r-source stretches`, then `refit_r_coinfected.py`, then "
         "`fit_linear_K_age.py`. Software: Python 3 (NumPy, SciPy, pandas, scikit-learn, Matplotlib, SymPy), "
         "R with DADA2, and cutadapt.", "",
         "== Data", "",
         f"All results use `processed/clean/pa_sa_fit_dupavg.csv`: {len(df):,} samples from {n_pat} patients in "
         "six public 16S rRNA sequencing studies (@tab-sources). The raw reads can be downloaded from the "
         "European Nucleotide Archive (#link(\"https://www.ebi.ac.uk/ena\")[ebi.ac.uk/ena]) with these "
         "accessions; the programs in @app-pipeline turn them into this table. @tab-columns describes its "
         "columns and @tab-rows shows example rows. The full table is provided as a supplementary file.", ""]

    g = df.groupby("dataset").agg(n=("P", "size"), pt=("subject", "nunique"),
                                  lo=("age_years", "min"), hi=("age_years", "max")).sort_values("lo")
    rows = []
    for acc, r in g.iterrows():
        rows += [cell(acc), cell(STUDY[acc]), cell(f"{int(r.n):,}"), cell(int(r.pt)),
                 cell(f"{r.lo:.1f}–{r.hi:.1f}")]
    L += ["#figure(caption: [Data sources (after cleaning and averaging same-timepoint samples).],",
          "  text(size: 10pt, table(columns: 5, align: (left, left, right, right, right),",
          "    table.hline(), [*Accession*], [*Study*], [*Samples*], [*Patients*], [*Ages (years)*], table.hline(stroke: 0.5pt),",
          "    " + ", ".join(rows) + ",",
          "    table.hline(stroke: 0.5pt), [Total], [], " + cell(f"{len(df):,}") + ", " + cell(int(g.pt.sum())) + ", [],",
          "    table.hline())))<tab-sources>", ""]

    rows = []
    for c, m in COLUMNS:
        rows += ["[#raw(" + s(c) + ")]", "[" + m + "]"]
    L += ["#figure(caption: [Columns of `pa_sa_fit_dupavg.csv`.],",
          "  text(size: 10pt, table(columns: (auto, 1fr), align: left,",
          "    table.hline(), [*Column*], [*Meaning*], table.hline(stroke: 0.5pt),",
          "    " + ", ".join(rows) + ",",
          "    table.hline())))<tab-columns>", ""]

    cols = ["dataset", "subject", "age_years", "sample_type", "total_reads", "P", "S", "state"]
    head = df.sort_values(["dataset", "subject", "age_years"]).groupby("dataset").head(2)[cols]
    rows = []
    for r in head.itertuples():
        rows += [cell(r.dataset), cell(r.subject), cell(f"{r.age_years:.2f}"), cell(r.sample_type),
                 cell(f"{int(r.total_reads):,}"), cell(f"{r.P:.3f}"), cell(f"{r.S:.3f}"), cell(r.state)]
    L += ["#figure(caption: [First two rows of each study in the data table (selected columns).],",
          "  text(size: 10pt, table(columns: 8, align: (left, left, right, left, right, right, right, left),",
          "    table.hline(), [*dataset*], [*subject*], [*age (y)*], [*sample*], [*reads*], [*$P$*], [*$S$*], [*state*],",
          "    table.hline(stroke: 0.5pt),",
          "    " + ", ".join(rows) + ",",
          "    table.hline())))<tab-rows>", ""]

    n_lines = 0
    part = None
    for prt, title, lab, files in STAGES:
        if prt != part:
            part = prt
            head, intro = PARTS[prt]
            L += ["#pagebreak()", f"#heading(level: 2, numbering: none)[{head}]", "", intro, ""]
        else:
            L += ["#pagebreak()"]
        L += [f"== Programs: {title} <{lab}>", ""]
        for path, run, desc in files:
            n_lines += open(os.path.join(ROOT, path), encoding="utf-8").read().count("\n")
            L += [f"=== #raw({s(path)})", "", desc]
            if run:
                L += ["", "_Run:_ #raw(" + s(run) + ")"]
            ext = os.path.splitext(path)[1]
            L += ["", f"#listing({s('/' + path)}, {s(LANG[ext])})", ""]
    open(os.path.join(OUT, "appendix.typ"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print(f"{n_lines} code lines")


main()
