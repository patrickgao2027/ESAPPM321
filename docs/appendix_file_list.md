# Appendix: programs and data used in the report

This list covers what the results section (`docs/results_section_draft.md`) uses: the option 2 model on the duplicate-averaged table.
Every program below has a header that says what it does, its inputs and outputs, and how to run it.
Every function has a docstring and the non-obvious steps have comments.

Run every model-stage script (B2 onward) with these two settings (PowerShell):

```
$env:CF_DATA="processed/clean/pa_sa_fit_dupavg.csv"; $env:CF_RESULTS="results/dupavg"
```

## A. Data

| File | What it is | Include as |
|---|---|---|
| `processed/clean/pa_sa_fit_dupavg.csv` | **Main table** used for every result: 2,590 samples, 263 patients | First rows + a description of each column; full file (≈420 KB) as a supplement or link |
| `processed/clean/pa_sa_fit.csv` | Table before same-timepoint samples were averaged (2,751 rows) | Column description only |
| `docs/data_citations.md` | ENA/SRA accessions and papers for the 6 datasets | Cite in References; list accessions in the appendix |

The raw FASTQ reads are far too large to print. Give the accession numbers so anyone can re-download them.

## B. Programs, in the order they run

### B1. Data pipeline (raw reads → table)
1. `data_prep/fetch_cf_data.py`: downloads reads and metadata from ENA/NCBI, plus paper supplements
2. `processing/config.py`: per-dataset settings (primers, read layout, paths)
3. `processing/01_prep_reads.py`: primer trimming (cutadapt)
4. `processing/02_dada2.R`: DADA2 denoising and SILVA 138.2 taxonomy
5. `processing/03_pa_sa_tables.py`: Pseudomonas/Staphylococcus relative abundance per sample; one combined table
6. `processing/04_clean_fit_table.py`: CF samples only, ≥1,000 reads, presence/state → `pa_sa_fit.csv`
7. `processing/05_average_duplicates.py`: averages same-timepoint samples → `pa_sa_fit_dupavg.csv`

### B2. Model and shared helpers (imported by everything below)
8. `model/baseline_model.py`: the LV equations, fixed points, Jacobian and stability
9. `model/fit_utils.py`: data loading, co-infected trajectories, file locations
10. `growth_rates/fit_growth_rates.py`: only its search bounds and logistic formula are used (imported by 12)

### B3. Parameter estimation (Section 4 parameter table)
11. `carrying_capacity/find_K_by_age.py --edges 1 18 30`: K_s(t), K_p(t) lines (§4.1)
12. `age_groups/fit_linear_K_age.py`: model building blocks: K(age), simulation, equilibrium, loss, α limits
13. `age_groups/refit_r_coinfected.py`: fits r_s, r_p, α_sp and α_ps together on the co-infected trajectories

Scripts 12 and 13 read each other's output, so the order is: `fit_linear_K_age.py --r-source stretches`, then `refit_r_coinfected.py`, then `fit_linear_K_age.py`. Each header explains this.

### B4. Results and figures
14. `analysis/stability_by_age.py` (**new**): Table Y in §4.2 (E\*, eigenvalues, settling times), plus the ages 17.1 y, 19.1 y and 54.6 y
15. `analysis/simulate_trajectories.py --option 2 --r-source coinfected`: forward simulations, crossover 20.8 y, settling 2.7 y (§4.3)
16. `analysis/pa_share_by_band.py` (**new**): Table Z in §4.4 (PA share by age band, with and without competition)
17. `analysis/poster_option2.py`: dominance accuracy (balanced accuracy), Spearman trend, R², figs 2, 3, 5, 6
18. `analysis/poster_simulation.py`: Fig. fig4_poster_simulation
19. `analysis/poster_phase_portrait.py`: Fig. fig9_phase_portraits_by_age

## C. Corrections needed in the results draft

These came up while checking the code against the text:

1. **§4.3, "the initial abundances of all 78 patients":** wrong. The 78 runs are **hypothetical starting points** on a 12 × 12 grid of (S0, P0) with S0 + P0 ≤ 1, not patients from the data. Suggested wording: "from 78 initial conditions covering the feasible (S0, P0) plane".
2. **§4.2, "about age 54.6, which is the oldest age in the dataset":** 54.6 y is the oldest age among the co-infected trajectories used in the fit. The oldest sample in the whole table is 55.1 y. Suggested wording: "the oldest age in the co-infected trajectories used for fitting".

## D. Leave out

These programs aren't used by the results in the report, so including them would count as extraneous material:
- `claude_proposals/` (all of it), plus the untracked `age_groups/fit_age_alpha_constK.py`, `fit_alpha_regimes.py`, `fit_logistic_alpha*.py`
- earlier/alternative fits: `fitting/`, `alphas/`, `age_groups/fit_by_age_group.py`, `fit_hump_alpha.py`, `fit_linear_K_linear_alpha.py`, `fit_one_alpha_varying.py`, `fit_pediatric_coexistence.py`, `carrying_capacity/find_K.py`, `K_quantile_experiments.py`, `fit_K_age_curves.py`
- exploratory analysis: `analysis/compare_model_options.py`, `duplicates_sensitivity.py`, `periodogram_daily.py`, `stretch_*.py`, `transition_*.py`, `model_runner.py`, `fixed_points_analysis.py`, `model_metrics.py`, `param_targets.py`, `describe_data.py`, `poster_equation_images.py`, `plot_stretches_by_age.py`
- notebooks (`notebooks/`), tests, setup files (`environment.yml`, `SETUP_WSL2.md`)

Possible exception: if the Analysis section mentions the option 1/3 comparison or the duplicate-averaging sensitivity check, add `analysis/compare_model_options.py` or `analysis/duplicates_sensitivity.py`.
