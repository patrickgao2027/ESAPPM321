// Appendix: programs and data. Compile from the project folder:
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

= Appendix: programs and data

#outline(title: [Contents of the appendix], depth: 3, indent: auto)
#pagebreak()

== How to reproduce the results

The programs are in two parts. Part 1 holds the model and the parameter fitting; Part 2 holds the supporting code for data processing and figures. Within each part they are listed in the order they run. Each one starts with a short header saying what it does, where its output goes, and how to run it; every function has a docstring. The Part 1 and figure programs are run from the project folder with two environment variables that select the data table and the results folder:

```bash
export CF_DATA=processed/clean/pa_sa_fit_dupavg.csv
export CF_RESULTS=results/dupavg
```

`fit_linear_K_age.py` and `refit_r_coinfected.py` read each other's output, so they run in this order: `fit_linear_K_age.py --r-source stretches`, then `refit_r_coinfected.py`, then `fit_linear_K_age.py`. Software: Python 3 (NumPy, SciPy, pandas, scikit-learn, Matplotlib, SymPy), R with DADA2, and cutadapt.

== Data

All results use `processed/clean/pa_sa_fit_dupavg.csv`: 2,590 samples from 263 patients in six public 16S rRNA sequencing studies (@tab-sources). The raw reads can be downloaded from the European Nucleotide Archive (#link("https://www.ebi.ac.uk/ena")[ebi.ac.uk/ena]) with these accessions; the programs in @app-pipeline turn them into this table. @tab-columns describes its columns and @tab-rows shows example rows. The full table is provided as a supplementary file.

#figure(caption: [Data sources (after cleaning and averaging same-timepoint samples).],
  text(size: 10pt, table(columns: 5, align: (left, left, right, right, right),
    table.hline(), [*Accession*], [*Study*], [*Samples*], [*Patients*], [*Ages (years)*], table.hline(stroke: 0.5pt),
    [#"PRJNA1019921"], [#"Steinberg et al. (2024)"], [#"924"], [#"50"], [#"0.1–1.1"], [#"PRJNA1119982"], [#"Knoll et al. (2026)"], [#"55"], [#"8"], [#"4.9–13.6"], [#"PRJNA594304"], [#"Caverly et al. (2021)"], [#"249"], [#"54"], [#"6.0–54.6"], [#"PRJNA423040"], [#"Carmody et al. (2018)"], [#"623"], [#"110"], [#"6.0–53.8"], [#"PRJNA1080555"], [#"Knoll et al. (2025)"], [#"227"], [#"35"], [#"6.2–55.1"], [#"PRJEB36034"], [#"Raghuvanshi et al. (2020)"], [#"512"], [#"6"], [#"24.0–43.7"],
    table.hline(stroke: 0.5pt), [Total], [], [#"2,590"], [#"263"], [],
    table.hline())))<tab-sources>

#figure(caption: [Columns of `pa_sa_fit_dupavg.csv`.],
  text(size: 10pt, table(columns: (auto, 1fr), align: left,
    table.hline(), [*Column*], [*Meaning*], table.hline(stroke: 0.5pt),
    [#raw("dataset")], [BioProject accession of the study], [#raw("subject_id, subject")], [patient ID (`subject_id` is unique across studies)], [#raw("run_accession")], [sequencing run accession (one per sample)], [#raw("age_years")], [patient age at sampling, in years (the model's time variable $t$)], [#raw("age_bin")], [age class used for summaries], [#raw("day")], [study day, or days since the patient's first visit, where available], [#raw("sample_type")], [sputum, throat swab or nasal swab], [#raw("clinical_state")], [clinical status at sampling, where reported], [#raw("total_reads")], [bacterial reads in the sample (the denominator of the abundances)], [#raw("P, S")], [relative abundance of _Pseudomonas_ and _Staphylococcus_ (0–1)], [#raw("pa_present, sa_present")], [abundance above 0.01], [#raw("state")], [SA, PA, both or none], [#raw("pa_species_rel, sa_species_rel")], [species-level abundance (not used: short reads rarely resolve species)], [#raw("n_same_timepoint")], [number of samples averaged into this row], [#raw("pa/sa_culture_cfu_per_ml, use_for_fit")], [only used for the separate culture dataset (empty / true here)],
    table.hline())))<tab-columns>

#figure(caption: [First two rows of each study in the data table (selected columns).],
  text(size: 10pt, table(columns: 8, align: (left, left, right, left, right, right, right, left),
    table.hline(), [*dataset*], [*subject*], [*age (y)*], [*sample*], [*reads*], [*$P$*], [*$S$*], [*state*],
    table.hline(stroke: 0.5pt),
    [#"PRJEB36034"], [#"CF066"], [#"43.10"], [#"sputum"], [#"39,421"], [#"0.179"], [#"0.001"], [#"PA"], [#"PRJEB36034"], [#"CF066"], [#"43.11"], [#"sputum"], [#"19,668"], [#"0.299"], [#"0.000"], [#"PA"], [#"PRJNA1019921"], [#"2000"], [#"0.17"], [#"nasal"], [#"13,703"], [#"0.001"], [#"0.001"], [#"none"], [#"PRJNA1019921"], [#"2000"], [#"0.21"], [#"nasal"], [#"35,061"], [#"0.001"], [#"0.156"], [#"SA"], [#"PRJNA1080555"], [#"IMP11"], [#"51.25"], [#"sputum"], [#"14,643"], [#"0.000"], [#"0.000"], [#"none"], [#"PRJNA1080555"], [#"IMP11"], [#"51.52"], [#"throat"], [#"9,449"], [#"0.000"], [#"0.001"], [#"none"], [#"PRJNA1119982"], [#"BL"], [#"9.63"], [#"throat"], [#"33,154"], [#"0.000"], [#"0.000"], [#"none"], [#"PRJNA1119982"], [#"BL"], [#"9.87"], [#"throat"], [#"9,949"], [#"0.000"], [#"0.003"], [#"none"], [#"PRJNA423040"], [#"108"], [#"20.26"], [#"sputum"], [#"4,198"], [#"0.000"], [#"0.000"], [#"none"], [#"PRJNA423040"], [#"108"], [#"22.18"], [#"sputum"], [#"3,189"], [#"0.000"], [#"0.000"], [#"none"], [#"PRJNA594304"], [#"1034"], [#"36.73"], [#"sputum"], [#"4,897"], [#"0.057"], [#"0.073"], [#"both"], [#"PRJNA594304"], [#"1037"], [#"29.73"], [#"sputum"], [#"12,496"], [#"0.527"], [#"0.001"], [#"PA"],
    table.hline())))<tab-rows>

#pagebreak()
#heading(level: 2, numbering: none)[Part 1: Model and parameter fitting]

The model equations, the parameter fits, and the analysis of the fitted model. Every parameter value and every table in the results section comes from these programs.

== Programs: Model and shared helpers <app-model>

=== #raw("model/baseline_model.py")

The competitive Lotka–Volterra equations, their four fixed points, and the Jacobian eigenvalues used to classify each fixed point. Every later program uses these functions.

#listing("/model/baseline_model.py", "python")

=== #raw("model/fit_utils.py")

Loads the data table, extracts the patient trajectories used for fitting, and sets the data and results locations.

#listing("/model/fit_utils.py", "python")

=== #raw("growth_rates/fit_growth_rates.py")

Included because `fit_linear_K_age.py` imports its search bounds for $r$ and its logistic-curve formula. Its own stretch-based estimate of $r$ was not used (see its header).

#listing("/growth_rates/fit_growth_rates.py", "python")

#pagebreak()
== Programs: Parameter estimation <app-fit>

=== #raw("carrying_capacity/find_K_by_age.py")

Estimates the carrying capacities $K_s (t)$ and $K_p (t)$ as straight lines in age, fitted to each patient's peak abundance in single-species samples.

_Run:_ #raw("python carrying_capacity/find_K_by_age.py --edges 1 18 30")

#listing("/carrying_capacity/find_K_by_age.py", "python")

=== #raw("age_groups/fit_linear_K_age.py")

Building blocks of the age-dependent model used by the programs below: $K(t)$, simulation along a patient's sample ages, the coexistence point, the least-squares loss, and the largest $alpha$ values that keep the coexistence point positive.

_Run:_ #raw("python age_groups/fit_linear_K_age.py")

#listing("/age_groups/fit_linear_K_age.py", "python")

=== #raw("age_groups/refit_r_coinfected.py")

Fits $r_s$, $r_p$, $alpha_(s p)$ and $alpha_(p s)$ together by constrained least squares (SLSQP, seven starting points) on the co-infected patient trajectories, with $K(t)$ fixed.

_Run:_ #raw("python age_groups/refit_r_coinfected.py")

#listing("/age_groups/refit_r_coinfected.py", "python")

#pagebreak()
== Programs: Model analysis: stability, simulation and PA share <app-analysis>

=== #raw("analysis/stability_by_age.py")

Fixed points and Jacobian eigenvalues at fixed ages (Table Y), settling times, and the ages where $K_s = K_p$, $S^* = P^*$ and $S^* = 0$.

_Run:_ #raw("python analysis/stability_by_age.py")

#listing("/analysis/stability_by_age.py", "python")

=== #raw("analysis/simulate_trajectories.py")

Simulates the fitted model forward from 78 initial conditions at several starting ages; reports the SA-to-PA crossover age and the time to reach equilibrium.

_Run:_ #raw("python analysis/simulate_trajectories.py --option 2 --r-source coinfected")

#listing("/analysis/simulate_trajectories.py", "python")

=== #raw("analysis/pa_share_by_band.py")

Observed and predicted PA share $P slash (S + P)$ in each age band, with and without competition (Table Z).

_Run:_ #raw("python analysis/pa_share_by_band.py")

#listing("/analysis/pa_share_by_band.py", "python")

#pagebreak()
#heading(level: 2, numbering: none)[Part 2: Supporting code (data processing and figures)]

Programs that turn the raw sequencing reads into the data table, and programs that draw the figures. They involve no parameter fitting and are included for completeness. `poster_option2.py` also computes the dominance accuracy, Spearman trend and $R^2$ values.

== Programs: Data pipeline: raw sequencing reads to the model table <app-pipeline>

=== #raw("data_prep/fetch_cf_data.py")

Downloads the run lists, sample metadata and FASTQ read files for each BioProject from ENA/NCBI, plus the paper supplements that hold clinical data not deposited with the reads. Every download is checked against its MD5 checksum.

_Run:_ #raw("python data_prep/fetch_cf_data.py")

#listing("/data_prep/fetch_cf_data.py", "python")

=== #raw("processing/config.py")

Settings for each dataset (read layout, primers, amplicon length) and shared paths, used by the other pipeline steps.

#listing("/processing/config.py", "python")

=== #raw("processing/01_prep_reads.py")

Run once per dataset (`<ACC>` is its BioProject accession). Removes the PCR primers from the reads (cutadapt) and writes the file list that DADA2 reads.

_Run:_ #raw("python processing/01_prep_reads.py <ACC>")

#listing("/processing/01_prep_reads.py", "python")

=== #raw("processing/02_dada2.R")

Quality filtering, error-model denoising and chimera removal with DADA2, giving exact amplicon sequence variants (ASVs) per sample, then genus and species assignment against SILVA 138.2.

_Run:_ #raw("Rscript processing/02_dada2.R processed/<ACC> processed/ref")

#listing("/processing/02_dada2.R", "r")

=== #raw("processing/03_pa_sa_tables.py")

Computes each sample's relative abundance of _Pseudomonas_ and _Staphylococcus_ (target reads divided by bacterial reads, after removing contaminants found in negative controls), joins it to the metadata, and puts all datasets into one common table.

_Run:_ #raw("python processing/03_pa_sa_tables.py")

#listing("/processing/03_pa_sa_tables.py", "python")

=== #raw("processing/04_clean_fit_table.py")

Keeps CF samples with at least 1,000 reads, defines presence (abundance $> 0.01$) and the infection state (SA, PA, both, none), and writes `pa_sa_fit.csv`.

_Run:_ #raw("python processing/04_clean_fit_table.py")

#listing("/processing/04_clean_fit_table.py", "python")

=== #raw("processing/05_average_duplicates.py")

Averages samples taken from the same patient at the same age into one sample, giving the table used for every result, `pa_sa_fit_dupavg.csv`.

_Run:_ #raw("python processing/05_average_duplicates.py")

#listing("/processing/05_average_duplicates.py", "python")

#pagebreak()
== Programs: Figures <app-figures>

=== #raw("analysis/poster_option2.py")

Dominance accuracy (balanced accuracy), the Spearman trend test, $R^2$ on individual trajectories, and the equilibrium, PA-share and confusion-matrix figures.

_Run:_ #raw("python analysis/poster_option2.py")

#listing("/analysis/poster_option2.py", "python")

=== #raw("analysis/poster_simulation.py")

Figure of the simulated trajectories settling onto the moving equilibrium.

_Run:_ #raw("python analysis/poster_simulation.py")

#listing("/analysis/poster_simulation.py", "python")

=== #raw("analysis/poster_phase_portrait.py")

Phase portraits with $K$ frozen at several ages: flow field, nullclines and coexistence point.

_Run:_ #raw("python analysis/poster_phase_portrait.py")

#listing("/analysis/poster_phase_portrait.py", "python")

