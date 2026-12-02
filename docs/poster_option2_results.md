# Option 2 results for the poster and report

Written 2026-11-27. This covers the work from the question "are we calculating R² correctly?" onward. It is the material to be reported.

- **Data:** the averaged table `processed/clean/pa_sa_fit_dupavg.csv`: 2,590 samples, with same-timepoint samples averaged into one.
- **Model:** option 2, with carrying capacities linear in age and one constant pair of alphas.
- **Figures and tables:** `results/dupavg/poster_option2/` (paths below are relative to this file).

---

## 1. The model (option 2)

```
dS/dt = r_s S (1 − (S + α_sp P) / K_s(age))
dP/dt = r_p P (1 − (P + α_ps S) / K_p(age))        time = age in years
```

| Parameter | Value | Estimated from |
|---|---|---|
| K_s(age) | 0.534 − 0.00627·age | linear least-squares fit to each patient's peak SA abundance in SA-only samples |
| K_p(age) | 0.283 + 0.00843·age | the same for PA, in PA-only samples |
| r_s | 1.39 per year | fitted together with the alphas on the co-infected trajectories, with K(age) fixed (see section 1a) |
| r_p | 1.04 per year | as above |
| α_sp | 0.258 | as above; sits on its upper limit, set by the requirement that S\* stays positive at the oldest age in the data |
| α_ps | 0.350 | as above |

- **Constraints on the fit:**
  - 0.01 ≤ r ≤ 50 per year
  - 0 ≤ α ≤ 20
  - α_sp·α_ps < 1
  - the coexistence point is positive at every age in the data
- **Derived values:**
  - the K lines cross (K_s = K_p) at **17.1 years**
  - the equilibrium crosses (S\* = P\*) at **19.1 years**, from (1+α_ps)K_s = (1+α_sp)K_p
- **Scripts:**
  - `carrying_capacity/find_K_by_age.py` (K lines)
  - `age_groups/refit_r_coinfected.py` (r and alphas)
  - `analysis/poster_option2.py` (collects everything)

### 1a. How r was obtained

**The data:** the co-infected trajectories. For each patient with at least one co-infected sample, every sample from the first co-infected one onward, with at least 3 such samples. That gives 75 patients and 798 compared samples.

**The fit:**
1. For each patient, start the model at their first sample's observed S and P, at that age.
2. Integrate forward with K changing with age (LSODA).
3. Read off S and P at each later sample's age.
4. Minimise the summed squared differences between model and observed S and P, over every sample and every patient.
5. r_s, r_p, α_sp and α_ps are fitted together with SLSQP. K(age) stays fixed at the linear fit.

**Checking the answer:** the optimiser was started from 7 points, with r from 0.3 to 8 per year. All 7 converged to r_s ≈ 1.39, r_p ≈ 1.04 (same error, 110.44), so the data determine r.

**Why not the single-species stretches?** The first version took r from logistic curves fitted to single-species stretches, each forced to start at the stretch's first sample. That gave r_s = 8.1 and r_p = 7.1 per year, but the forced start is what made a high r look best: the curve jumps from one noisy first sample to K. With the starting value left free, the stretches prefer r near 0 and fit no better than a flat line at each stretch's mean. The stretches therefore can't identify r; the co-infected trajectories, which follow patients over years, can.

| | r from stretches (first version) | r from co-infected trajectories (used) |
|---|---|---|
| r_s / r_p (per year) | 8.14 / 7.12 | 1.39 / 1.04 |
| α_sp / α_ps | 0.258 / 0.368 | 0.258 / 0.350 |
| Fit error on the co-infected trajectories | 133.98 | 110.44 |
| Equilibrium crossover | 19.5 y | 19.1 y |
| Balanced accuracy / κ | 0.814 / 0.63 | 0.814 / 0.63 |

### 1b. How fast the model settles

**Method:** the standard linear stability analysis at the coexistence point. Near equilibrium a disturbance shrinks like e^(λt), where λ are the eigenvalues of the Jacobian there. The slower eigenvalue sets the settling time: 1/|λ| is the time to close about 63% of the gap, and 3/|λ| the time to get within about 5%.

| Age | S\* | P\* | Eigenvalues (per year) | Slow time scale 1/\|λ\| | Within 5% (3/\|λ\|) |
|---|---|---|---|---|---|
| 0.5 | 0.50 | 0.11 | −1.36, −0.35 | 2.8 y | about 8.5 y |
| 10 | 0.41 | 0.22 | −1.32, −0.53 | 1.9 y | about 5.7 y |
| 19 | 0.33 | 0.33 | −1.26, −0.61 | 1.6 y | about 4.9 y |
| 30 | 0.23 | 0.46 | −1.17, −0.63 | 1.6 y | about 4.8 y |
| 45 | 0.09 | 0.63 | −1.07, −0.41 | 2.4 y | about 7.3 y |

The populations settle on a time scale of about 1.6–2.8 years and are within 5% of equilibrium after about 5–8 years. Both eigenvalues are real and negative at every age, so the coexistence point is a stable node.

![Equilibrium vs age](../results/dupavg/poster_option2/fig3_equilibrium_option2.png)
![K by age](../results/dupavg/poster_option2/fig2_K_by_age.png)

**Why option 2:**
- **Option 1** (constant K) has no age dependence and can't show a transition.
- **Option 3** (pediatric and adult alphas) does well, but its pediatric equilibrium leaves the coexistence region, and the curves jump at age 18. It goes in the written report as the natural next step (alphas that change with age), not on the poster.

---

## 2. The PA share D: what it is and where it is used

- **Definition:** for every sample with PA or SA present (S + P > 0.02):
  **D = P / (S + P)**. It is 0 for pure SA, 0.5 for equal amounts and 1 for pure PA.
- **Model version:** at each age, the model's equilibrium gives **D\* = P\* / (S\* + P\*)**.
- **Why it's legitimate:** D is the log-ratio log(P/S) rescaled onto 0–1. The log-ratio is the standard way to compare two taxa in relative-abundance (compositional) data (Aitchison 1986). D ignores the rest of the community and compares only PA against SA.
- **"PA dominant"** means D > 0.5, i.e. P > S.

**Where D is used:**

| Use | What is computed | Section |
|---|---|---|
| Data trend | Spearman correlation of each patient's mean age with mean D | 3 |
| Dominance | Observed D > 0.5 vs model D\* > 0.5 at that age, giving balanced accuracy and Cohen's κ | 5 |
| Size of the share | Mean D vs mean D\* per age band (<1, 1–18, 18–30, 30+) | 3 and 7 |

![PA share vs age](../results/dupavg/poster_option2/fig5_pa_share_option2.png)

---

## 3. Data trend: PA share rises with age (no model involved)

**Method:**
- Each patient becomes one point: their mean age and their mean D. This avoids pseudoreplication (Hurlbert 1984), meaning repeated samples from one patient counted as independent evidence.
- A Spearman rank correlation then tests whether older patients tend to have a higher share, without assuming a straight line (Spearman 1904).

| Samples used | Patients | Samples | Spearman ρ | p |
|---|---|---|---|---|
| All with PA or SA present | 212 | 1,635 | **0.45** | 8 × 10⁻¹² |
| Co-infected only | 92 | 363 | **0.33** | 0.001 |

**Share of samples where PA dominates, by age band** (all samples with PA or SA present):

| Age | Samples | Patients | PA dominant | Mean PA share D |
|---|---|---|---|---|
| under 1 | 540 | 49 | 16% | 0.19 |
| 1–18 | 135 | 43 | 36% | 0.37 |
| 18–30 | 528 | 86 | 83% | 0.82 |
| 30 and over | 432 | 55 | 84% | 0.85 |

The data switch from mostly SA-dominant to mostly PA-dominant between the 1–18 and 18–30 bands.

![Trend, one point per patient](../results/dupavg/poster_option2/fig8_trend_patients.png)

Tables: `trend.csv`, `band_dominance.csv`, `band_pa_share.csv`.

---

## 4. Simulated trajectories: where the model crosses from SA to PA

**Method** (`analysis/simulate_trajectories.py --option 2 --r-source coinfected`):
- The fitted model is started from **702 initial conditions**:
  - S0 and P0 on a 12 × 12 grid between 0.01 and 0.95, keeping pairs with S0 + P0 ≤ 1 (78 pairs);
  - start ages 0.1, 1, 2, 5, 10, 15, 20, 25 and 30.
- Each run is integrated to age 55 with LSODA. Steps are fine in the first year and every 0.01 years after that.
- **Crossover of a run** is the age at which P overtakes S and stays ahead until 55.

**Results:**
- **Every run started at age 10 or younger crosses at 20.8 years.** That's 390 runs, all within 20.5–21.4 years whatever their starting S and P (median 20.8 at each start age).
- The equilibrium crosses at 19.1 years. The runs lag it by about 1.7 years, because the equilibrium keeps moving and the populations take years to catch up (section 1b).
- **Settling:** runs take roughly 5–10 years to join the equilibrium curve, then follow it as K changes with age.
- **Runs started at 15 or later:** started close to or after the crossover, they either cross within a few years while settling or are PA-dominant from the start. That reflects the starting point, not an age effect.
- **Option 1 for comparison:** no age crossover, because its equilibrium has P > S at every age.

![Simulated trajectories](../results/dupavg/poster_option2/fig4_simulation_timeseries.png)
![First year after start](../results/dupavg/poster_option2/fig4b_simulation_first_year.png)
![Crossover ages](../results/dupavg/poster_option2/fig4c_crossover_hist.png)

Table: `simulation_crossover_summary.csv`. Every run is in `results/dupavg/simulations/option2_full/trajectories.csv`.

**Model vs data:** the model's crossover (20.8 years) falls just after the data's switch between the 1–18 band (36% PA dominant) and the 18–30 band (83%).

---

## 5. Dominance agreement: balanced accuracy and Cohen's κ

**Question:** for each sample, does the model name the right dominant species for that patient's age?

- **The model's call:** P\* > S\* at the sample's age.
- **The observed call:** P > S.
- **Accuracy:** the share of samples where the two calls match.
  - On its own it's misleading: 57% of samples are PA-dominant, so always guessing "PA" already scores 0.574.
- **Balanced accuracy:** the average of the hit rate on PA-dominant samples and on SA-dominant samples. Always guessing one species scores 0.5 (Brodersen et al. 2010).
- **Cohen's κ:** agreement beyond chance (Cohen 1960).
  - **What "chance" means:** the agreement two calls would reach if they were unrelated, given how often each says "PA".
  - **Scale:** κ = 0 is chance level and 1 is perfect agreement.
  - **Reading** (Landis & Koch 1977): 0.21–0.40 fair, 0.41–0.60 moderate, 0.61–0.80 substantial.

**Worked example** (option 2, all 1,635 samples):

| | Model says PA | Model says SA |
|---|---|---|
| **Observed PA > SA** | 789 | 150 |
| **Observed SA > PA** | 148 | 548 |

```
accuracy          = (789 + 548) / 1635              = 0.818   (always guessing PA: 0.574)
hit rate on PA    = 789 / 939                       = 0.840
hit rate on SA    = 548 / 696                       = 0.787
balanced accuracy = (0.840 + 0.787) / 2             = 0.814
chance agreement  = (937·939 + 698·696) / 1635²     = 0.511
Cohen's κ         = (0.818 − 0.511) / (1 − 0.511)   = 0.63   (substantial)
```

| Samples | n | Accuracy | Always the majority species | Balanced accuracy | Cohen's κ |
|---|---|---|---|---|---|
| **All with PA or SA present** | 1,635 | **0.818** | 0.574 | **0.814** | **0.63** |
| Co-infected only | 363 | 0.661 | 0.523 | 0.659 | 0.32 |
| Single-species only | 1,272 | 0.862 | 0.589 | 0.860 | 0.72 |

**Headline:** the model identifies the dominant species correctly in 82% of samples, against 57% by always guessing PA. Balanced accuracy is 0.81 and κ = 0.63.

**Caveats to state:**
- **Overlap with the K data:** K was estimated from single-species samples, and those samples are part of this test, which is why agreement is highest on them (κ = 0.72). Co-infected samples are the independent part of the test, and agreement there is fair (κ = 0.32).
- **No p-values:** samples from one patient aren't independent, so these numbers describe agreement only.

![Dominance confusion matrices](../results/dupavg/poster_option2/fig6_dominance_confusion.png)

Table: `dominance_metrics.csv`. Script: `analysis/poster_option2.py`. The worked numbers come from `analysis/transition_explainer.py`.

---

## 6. Observed state transitions (no model involved)

**Method:** for every pair of consecutive samples from the same patient, record the state now and the state at the next sample. The states are SA only, both, PA only and neither. Pairs are grouped by age at the first sample of the pair, and each row is the probability of each next state.

| After **both**, next is… | infant (<1) | child (1–18) | adult (18+) |
|---|---|---|---|
| SA only | **0.42** | 0.14 | 0.07 |
| both | 0.35 | 0.59 | 0.72 |
| PA only | 0.10 | 0.27 | **0.18** |
| neither | 0.13 | 0.00 | 0.03 |
| (pairs) | 125 | 22 | 184 |

| Staying in the same state | infant | child | adult |
|---|---|---|---|
| PA only → PA only | 0.40 | 0.74 | **0.89** |
| SA only → SA only | 0.62 | 0.66 | 0.54 |

- **Co-infection resolves differently by age:** in infants it usually goes to SA, while in adults it persists and, when it ends, goes to PA more often.
- **Direct replacement is rare:** SA only → PA only happens 0.03–0.05 of the time at every age, so replacement goes through co-infection.
- **Persistence:** PA only is very persistent in adults.

![Transition matrix](../results/dupavg/poster_option2/fig7_transition_matrix.png)

Table: `transitions.csv` (counts and probabilities).

---

## 7. What drives the shift: K(age) or competition?

**Test:** rerun the dominance comparison with both alphas set to 0. That leaves only the carrying capacities, so the equilibrium is just S\* = K_s(age) and P\* = K_p(age).

| | Crossover age | Balanced accuracy (all) | κ (all) | κ (co-infected) | Mean PA share <1 / 1–18 / 18–30 / 30+ |
|---|---|---|---|---|---|
| Data | switches between 1–18 and 18–30 | — | — | — | 0.19 / 0.37 / 0.82 / 0.85 |
| **Option 2: K(age) + competition** | 19.1 (simulated 20.8) | 0.814 | 0.63 | 0.32 | 0.18 / 0.40 / 0.59 / 0.82 |
| K(age) only, α = 0 | 17.1 | 0.817 | 0.64 | 0.30 | 0.35 / 0.46 / 0.57 / 0.69 |
| Option 1: competition, constant K | none | 0.500 | 0.00 | 0.00 | 0.74 at every age |

**Interpretation:**
- **K(age) decides which species wins at which age.** With competition switched off, the dominance calls are just as good. With K held constant (option 1), there is no transition at all.
- **Competition sharpens the contrast.** Without it, the predicted PA share runs only from 0.35 in infants to 0.69 in adults. With the fitted alphas it runs from 0.18 to 0.82, close to the observed 0.19 and 0.85. The average gap between predicted and observed share across the four age bands halves, from 0.18 to 0.09. Competition also moves the crossover later, from 17.1 to 19.1 years.
- **The conclusion to state:** the transition is driven by the host environment changing with age, expressed as carrying capacities. The fitted competition is weak (α = 0.26 and 0.35) and amplifies the shift rather than causing it. Biologically, the airway becomes a better niche for PA and a worse one for SA as the disease progresses.
- **For the report:** alphas that change with age (option 3) are how competition itself could be made to change with age.

---

## 8. R²: is it calculated correctly, and is it the right metric?

**Definition:** R² = 1 − SSE(model) / SSE(predicting the mean).
- It is computed over every sample after a trajectory's first sample, since the first is the starting point.
- S and P are pooled.

**Correctness check:** two independent scripts give the same value.
- On the original table, `alphas/fit_alphas_staged.py` gives an LV loss of 47.22 against a mean-baseline loss of 44.34, so 1 − 47.22/44.34 = −0.065.
- `age_groups/fit_by_age_group.py` reports exactly −0.065.
- `analysis/model_metrics.py` recomputes it from scratch and gets the same value.
- **Negative R²** means predicting the overall mean does better. That's possible for a model like this, because it doesn't contain "predict the mean" as a special case.

**Option 2 on the averaged table** (r fitted on the co-infected trajectories):

| Trajectories | Patients | Scored samples | R² vs mean | R² of age-band means alone | Approximate noise ceiling |
|---|---|---|---|---|---|
| Co-infected visits | 45 | 261 | −0.10 | 0.20 | 0.76 |
| Everything after the first co-infection (the fitted set) | 75 | 798 | +0.05 | 0.23 | 0.74 |

With r from the stretches (first version) these were −0.11 and −0.15.

**Why R² is secondary:**
- **Wrong target:** the model's claim is the age pattern, not individual visits. R² mostly measures how close each visit is to the model's slowly moving equilibrium.
- **Large noise:** same-day duplicate samples in PRJEB36034 differ with an SD of about 0.14. That caps any model at R² ≈ 0.75. The estimate comes from only 16 pairs, so treat it as rough.
- **Easy baseline:** simply averaging by age band (<1, 1–18, 18–30, 30+) already reaches R² ≈ 0.2.

**Statement for the poster:** "The model does not predict individual visits well (R² ≈ 0.05); visit-to-visit variation is dominated by sampling noise. Its contribution is the age pattern of dominance."

**Dropped as not useful:** RMSE, MAE, ROC AUC, AIC, the patient-weighted R² and the "level R²". The logistic-regression crossover was also dropped and replaced by the simulations.

---

## 9. Averaging same-timepoint samples (why the averaged table)

- **Why:** same-day duplicate samples disagree a lot (median ΔP = 0.16 in PRJEB36034).
- **What was done:** 161 extra samples at 145 timepoints were averaged into one each, with state recomputed (present = abundance > 0.01). Most of them are throat-plus-sputum pairs from PRJNA1080555 (the ETI cohort).
- **Effect:**
  - parameters barely change;
  - R² rises by about 0.1 for every option;
  - the ranking of the options is unchanged.
- **Script:** `processing/05_average_duplicates.py`. The original table is untouched.
- **To rerun any script on the averaged table:**

```powershell
$env:CF_DATA="processed/clean/pa_sa_fit_dupavg.csv"; $env:CF_RESULTS="results/dupavg"
```

---

## 10. Poster checklist (option 2)

| Panel | File (`results/dupavg/poster_option2/`) | Key numbers |
|---|---|---|
| Data by age | `fig1_age_overview.png` | 2,590 samples; SA dominates in infants, PA in adults |
| K by age | `fig2_K_by_age.png`, `params_option2.csv` | K_s = 0.534 − 0.0063·age, K_p = 0.283 + 0.0084·age |
| Model equilibrium | `fig3_equilibrium_option2.png`, `params_option2.csv` | S\* = P\* at 19.1 years; r_s = 1.39, r_p = 1.04 per year; α_sp = 0.26, α_ps = 0.35 |
| Simulations | `fig4_simulation_timeseries.png`, `fig4b_…`, `fig4c_…` | 702 runs; every run started at age 10 or younger crosses at 20.8 years; settling takes about 5–8 years |
| PA share vs age | `fig5_pa_share_option2.png`, `band_pa_share.csv` | observed 0.19 / 0.37 / 0.82 / 0.85 vs model 0.18 / 0.40 / 0.59 / 0.82 |
| Dominance agreement | `fig6_dominance_confusion.png`, `dominance_metrics.csv` | 82% correct vs 57% by guessing; balanced accuracy 0.81; κ = 0.63 |
| State transitions | `fig7_transition_matrix.png`, `transitions.csv` | after co-infection: infants → SA 0.42; adults → PA 0.18 vs SA 0.07 |
| Data trend | `fig8_trend_patients.png`, `trend.csv` | ρ = 0.45 (212 patients, p < 10⁻¹¹) |
| Prediction (secondary) | `r2_option2.csv` | R² ≈ 0.05; noise ceiling ≈ 0.75 |

**Limitations box:**
- **Confounding:** age is mixed up with dataset, sample type (infant nasal swabs vs adult sputum) and sequencing region.
- **Missing ages:** ages 1–6 are nearly empty.
- **Data type:** relative abundance only.
- **Noise:** same-day samples differ by about 0.14 (SD).
- **Identifiability:** the alphas are only weakly pinned down by the data.
- **Overlap:** K comes from the single-species samples that are also part of the dominance test (see section 5).

---

## Sources
- Aitchison J (1986). *The Statistical Analysis of Compositional Data*. Chapman & Hall.
- Brodersen KH, Ong CS, Stephan KE, Buhmann JM (2010). The balanced accuracy and its posterior distribution. *Proc. 20th International Conference on Pattern Recognition*, 3121–3124.
- Cohen J (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement* 20:37–46.
- Hurlbert SH (1984). Pseudoreplication and the design of ecological field experiments. *Ecological Monographs* 54:187–211.
- Landis JR, Koch GG (1977). The measurement of observer agreement for categorical data. *Biometrics* 33:159–174.
- Spearman C (1904). The proof and measurement of association between two things. *American Journal of Psychology* 15:72–101.

**Online view:** https://claude.ai/artifact/8Tzi6vDkxhpF9Yv5QFfeU1 (private), updated 2026-11-28 to the new r (1.39 and 1.04 per year).

**Where the new r is now used:** `age_groups/fit_linear_K_age.py` defaults to `--r-source coinfected`, so `results/dupavg/age_groups/linear_K/params.json` holds r = 1.39 / 1.04 with every alpha refitted at that r. Option 3, the pediatric coexistence fit (setup B), the option comparison, the transition metrics and the varying-alpha experiments were all rerun from it. The stretch-based versions are kept in `linear_K_r_stretches/` and `pediatric_coexistence_r_stretches/`.

*Updated 2026-11-28: r refitted on the co-infected trajectories (sections 1, 1a, 1b, 4, 5, 7, 8 and 10).*
