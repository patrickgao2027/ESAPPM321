# Replicator (frequency) model of the PA share: Claude's proposal

> **Written by Claude (AI), not part of the user's own design.** The model, script and interpretation
> are Claude's.

## Why this model
The poster LV model had three structural problems:
- It treated relative abundance as population size.
- It treated age as one trajectory pooled across different people.
- It hid the environment inside K.

This model is built to avoid all three:

- **Variable:** the log-ratio y = log(P/S), with PA share x = P/(S+P). The ratio between two taxa doesn't depend on the other bacteria in the sample, so relative-abundance data measure it properly.
- **Dynamics:** two-species competition written in shares is replicator dynamics, dx/dt = x(1−x)·f. On the log scale that is dy/dt = f:

  ```
  dy = [ b0 + bE·age + bc·x + bT·treatment + bM·modulator + u_patient ] dt + s dW
  y_observed = y + noise(tau)
  ```

- **Competition is a single testable term, bc** (frequency dependence):
  - **bc = 0:** no competition effect.
  - **bc < 0:** the rarer species is favoured, giving a stable mixed balance. In LV terms, each species limits itself more than it limits the other (coexistence).
  - **bc > 0:** a tipping point or priority effect (bistable).
- **Fitted within patients:** a Kalman-filter likelihood that conditions on each patient's first visit. Only change *within* a patient informs the fit, not differences between people of different ages.
- **Nested models compared:**
  - `null`: drift only
  - `env`: age, treatment, modulator
  - `comp`: competition only
  - `full`: everything
- **Validation:** 5-fold patient cross-validation of next-visit predictions, plus a 100-replicate patient bootstrap.

**Run it** (about 16 minutes with the bootstrap; `--boot 0` for about 4):

```
CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/replicator_model/fit_replicator_sde.py
```

**Outputs:** in `output/` in this folder (kept apart from your `results/`):
- tables: `fits.csv`, `tests.csv`, `cv.csv`, `bootstrap_bc.csv`, `sensitivity_pseudocount.csv`, `predictive_check.csv`
- figures: `fig1_coefficients.png`, `fig2_predictive_check.png`, `fig3_prediction.png`

**Data:**
- `pa_sa_fit_dupavg.csv`, samples with S + P > 0.02, patients with at least 2 such visits.
- **All:** 158 patients, 1,581 visits. **Infants:** PRJNA1019921, 49 patients, 542 visits, first year of life. **Adults:** 18 and over, 89 patients, 917 visits.
- **Zeros:** handled with a pseudocount of 1e-4. Sensitivity runs use 1e-3 and 1e-5.

## Results

### Competition term bc (full model)

| Subset | bc (per year) | 95% CI (Hessian) | Bootstrap 95% | Bootstraps with bc < 0 | LR test, full vs env |
|---|---|---|---|---|---|
| All | −0.76 | −1.27 to −0.24 | −1.66 to −0.34 | 100% | χ² = 8.0, p = 0.005 |
| Infants | −7.0 | −13.7 to −0.2 | −200 (bound) to −1.5 | 100% | χ² = 5.2, p = 0.023 |
| Adults | −0.76 | −1.43 to −0.10 | −2.72 to 0.01 | 97% | χ² = 5.0, p = 0.026 |

**Pseudocount sensitivity:**
- **All and infants:** the result holds with every pseudocount.
- **Adults:** weaker at pseudocount 1e-5 (χ² = 2.7, p ≈ 0.10).

### Other terms

| Term | All | Infants | Adults |
|---|---|---|---|
| **Age, bE** | −0.24 ± 0.10 per decade | −9.4 ± 4.2 per year | −0.27 ± 0.14 per decade (not significant) |
| **Treatment / exacerbation, bT** | +0.65 ± 0.36 (not significant) | no labels | +0.22 ± 0.42 (not significant) |
| **Modulator, bM** | +1.3 ± 0.8 (not significant) | none | +2.4 ± 1.0, from 15 visits in 8 patients |
| **Process noise s** | 2.2 per √year | 3.0 per √year | 2.4 per √year |
| **Observation noise tau** | 1.8 | 2.2 | 1.4 |
| **Patient random effect** | → 0 (can't be estimated) | → 0 | → 0 |

The two noise sizes are on the log-ratio scale. Both are large.

### Prediction (5-fold patient cross-validation, next-visit log-ratio)

| Subset | Persistence | null | env | comp | full |
|---|---|---|---|---|---|
| All, RMSE | 2.85 | 2.57 | 2.53 | 2.52 | **2.50** |
| Infants, RMSE | 3.13 | 2.68 | **2.68** | 2.87 | 2.87 |
| Adults, RMSE | 2.53 | 2.36 | **2.31** | 2.34 | 2.32 |

Persistence means predicting each next visit with the last value.

## What it says
1. **The first estimated evidence about competition structure in this data, and it points to coexistence.**
   - Within patients, PA's share is pulled back toward a middle level: bc < 0 in all three subsets, with p ≤ 0.03 and 97–100% of bootstraps below 0.
   - That is negative frequency dependence. It fits each species limiting itself more than the other (stable coexistence), and is against tipping points or competitive exclusion.
   - The poster LV fits *imposed* coexistence through constraints. Here it's *estimated* from the data.
2. **It's weak in practice.**
   - In all data and adults, adding bc improves next-visit prediction by about 1% RMSE.
   - In infants it makes cross-validated prediction worse, a sign of overfitting. The infant bootstrap often runs to the bound, so the infant estimate isn't stable.
   - Most visit-to-visit change is noise (s and tau are both around 2 on the log scale).
3. **"Balance-dependent stabilising feedback" is all the data can show; it doesn't single out competition.** Other things also pull an extreme share back toward the middle:
   - treatment given when PA is high
   - immune control
   - the pseudocount floors created by zero counts

   So bc < 0 fits competition-driven coexistence, but it doesn't prove competition.
4. **The crossover isn't inside anyone's follow-up.**
   - Within infancy, the balance drifts toward SA (bE = −9.4 per year) as SA colonises.
   - Within adulthood there's no drift toward PA (bE about −0.27 per decade, not significant).
   - So the population-level SA→PA shift happens either in ages that weren't followed (about 1–18), or it reflects differences between cohorts and sample types.
   - The all-data age term mixes infancy and adulthood in one straight line. Don't interpret it, or the "stable share" it implies.
5. **Fig 2 (predictive check):**
   - Simulating each patient forward from their first visit reproduces the observed mean share by age, with or without bc.
   - That match comes mostly from patients starting at their own level and being followed for short windows. The rise from infants to adults in the "all" panel is different patients in different age groups, not something the model produces.
6. **Treatment** pushes the share toward PA, but not significantly. Treatment is confounded by indication: it's given when patients are sick.
7. **The modulator effect** (positive in adults) rests on 15 visits in 8 patients. Don't interpret it.

## How this compares with the poster model
- The poster model reproduced the population age pattern by building it into K.
- This model asks what happens *within* patients:
  - The age shift doesn't appear within anyone's follow-up.
  - There's in-sample evidence for a stabilising, coexistence-type balance.
  - That balance adds almost nothing to prediction.
- **The honest one-line summary:** "Within patients, the SA/PA balance is noisy and weakly self-stabilising (consistent with coexistence); the SA→PA transition itself is not observed within individuals in these data."

## Caveats
- **Gaussian noise on the log-ratio fits zero counts poorly.** A censored or zero-inflated observation model would be better.
- **Treatment labels exist in only two adult datasets.** Elsewhere a missing label is treated as "no treatment."
- **Time-varying covariates are taken from the visit that ends each interval.**
- **The p-values assume the model is correct and patients are independent.** The bootstrap is the more trustworthy interval.
- **The infant estimates are unstable**, as the bootstrap running to the bound shows.
