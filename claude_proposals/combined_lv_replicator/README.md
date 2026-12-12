# Combined LV + replicator model: Claude's proposal

> **Written by Claude (AI), not part of the user's own design.** It builds on the user's LV model (linear
> K by age, poster alphas) and Claude's replicator model (`claude_proposals/replicator_model/`).

## The idea: one model, two levels
- **Population level (your LV model):** the LV coexistence equilibrium sets the **set point** x\*(age), where the SA/PA balance sits at each age. This is the host-environment part.
- **Within-patient level (replicator):** each patient's log-ratio y = log(P/S) wanders around that set point with noise, pulled back at strength λ:

  ```
  dy = [ λ (x*(age) − x) + bT·treatment + bM·modulator + u_patient ] dt + s dW,     y_obs = y + noise
  x*(age) = LV equilibrium share = (Kp − a_ps Ks) / ((Kp − a_ps Ks) + (Ks − a_sp Kp))
  ```

- **How the levels connect:** each patient's **first visit** is drawn from the balance the dynamics settle into at that age. That makes the population level answer to the data, and single-visit patients count too. **Every later visit** tests the within-patient dynamics.
- **λ** is the replicator model's −b_c, the stabilising (coexistence-type) pull. Only the ratio Kp/Ks enters x\*, so K's overall scale cancels.
- **Fitting:** an extended Kalman filter likelihood on 212 patients and 1,635 visits (158 patients have at least 2 visits), with a 100-replicate patient bootstrap and 5-fold patient cross-validation.

| Version | Set point x\*(age) |
|---|---|
| J0 constant | the same at every age (no environment) |
| J1 LV, poster | your poster LV as it stands (K lines and alphas fixed) |
| J2 LV, refit | your K lines; a_sp and a_ps re-estimated jointly with the dynamics |
| J4 LV, K fitted | LV shape with the K ratio estimated inside the model, poster alphas. **The fair LV version for cross-validation:** J1 and J2 reuse K lines fitted on all patients, so their cross-validation leaks held-out data |
| J3 flexible | any sigmoid in age, as a benchmark |

**Run it** (about 40 minutes with the bootstrap; `--boot 0` for about 3):

```
CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/combined_lv_replicator/fit_combined.py
```

**Outputs:** in `output/` in this folder (kept apart from your `results/`):
- tables: `fits.csv`, `tests.csv`, `cv.csv`, `bootstrap.csv`, `predictive_check.csv`
- figures: `fig1_set_point.png`, `fig2_validation.png`, `fig3_predictive_check.png`

## Results

| | J0 constant | J1 LV poster | J2 LV refit | J4 LV, K fitted | J3 flexible |
|---|---|---|---|---|---|
| Parameters | 7 | 6 | 8 | 9 | 10 |
| AIC (lower is better) | 7852 | 7842 | 7839 | 7834 | **7807** |
| Set point at 0.5 / 10 / 20 / 40 y | .52 throughout | .18/.35/.51/.81 | .31/.47/.65/1.0 | .32/.69/.78/.85 | .15/.15/.93/.93 |
| Set point crosses 0.5 at | — | 19.2 y | 11.6 y | 3.2 y | 12.4 y (a step) |
| λ, stabilising pull (per year) | 0.32 | 0.42 | 0.42 | 0.52 | 1.03 |
| **CV first visit:** dominance balanced accuracy (age only) | 0.48 | 0.75 (leaky) | 0.73 (leaky) | 0.67 | **0.72** |
| **CV next visit:** RMSE log-ratio (persistence 2.85) | 2.52 | 2.53 | 2.52 | **2.51** | 2.53 |

**Bootstrap** (100 patient resamples):

| Quantity | 95% range |
|---|---|
| λ (J2) | 0.20 to 0.74 |
| λ (J4) | 0.24 to 0.96 |
| a_sp (J2) | 0.09 to 0.58 |
| a_ps (J2) | 0.02 to 0.52 |
| Crossover age (J2) | 9.5 to 21.7 y |
| Crossover age (J4) | 2.6 to 19.9 y |

**Tests** (`tests.csv`):

| Comparison | χ² | p |
|---|---|---|
| Age-dependent LV set point vs constant (J4 vs J0) | 21.5 | 0.00002 |
| λ > 0 vs λ = 0 | 12.6 | 0.0002 |
| Refitting the alphas (J2 vs J1) | 6.6 | 0.04 |

## What it says
1. **The combined model works as a structure.** The two levels separate cleanly:
   - The set point determines who is dominant **between** patients, i.e. which age group they're in.
   - The dynamics determine how a patient's balance moves **within** their follow-up.
   - Which set point version you use makes no difference to next-visit prediction (2.51–2.53 for all versions, against 2.85 for persistence).
2. **Population level: an age-dependent environment is needed.** Every age-dependent set point beats a constant one by a wide margin. This confirms your poster's main idea.
3. **But the LV shape isn't the best shape.**
   - A flexible sigmoid fits much better in-sample (AIC 27 lower than the fair LV version). What it picks is essentially a **step** around age 12 from 0.15 to 0.93, in the age range where there are hardly any data.
   - In fair cross-validation, the LV version with K fitted inside the model predicts first-visit dominance worse (0.67) than the flexible curve (0.72).
   - Your poster LV scores best (0.75), but that's because its K lines were fitted on all patients, including the held-out ones.
4. **Within patients: a weak but real stabilising pull.** λ ≈ 0.4–0.5 per year, with the bootstrap always above 0 and p = 0.0002. Half-way back to the set point takes roughly 5–10 years, so the pull is slow. This agrees with the replicator model's b_c < 0 and fits coexistence. It still can't single out competition as the cause (treatment, immunity and zero counts could do the same).
5. **Still not identifiable:**
   - **The alphas:** bootstrap ranges cover almost everything from 0 to 0.6.
   - **The crossover age:** anywhere from about 3 to 22 years depending on the version and the bootstrap sample.

   The reason is the same as before: ages 1–18 are almost empty, so where and how sharply the balance switches can't be pinned down. Combining the models doesn't fix a gap in the data.
6. **A clear misfit the combination exposes (Fig 3):**
   - The data are close to all-or-nothing. The median PA share is about 0 in children and about 1 in adults, because often one species is absent.
   - A Gaussian model on the log-ratio can't reproduce that. Simulated infants show too much PA (mean share 0.35–0.43 against 0.12–0.24 observed).
   - The fix is a two-part observation model: a presence/absence layer (the multistate Markov idea) plus the replicator share model when both species are present.
7. **Treatment visits are shifted toward PA** (b_T ≈ +0.6 to +0.7, p ≈ 0.02–0.05). This is almost certainly confounding by indication: samples are taken when patients are sick. **The modulator term** still rests on 15 visits.

## One-line summary
> "Linking the LV equilibrium (population level) to replicator dynamics (within patients) shows the age-dependent environment sets who dominates, while within patients the balance is noisy with a slow coexistence-type pull. The LV shape itself, the competition coefficients and the crossover age are not identifiable from these data."

## Caveats
- **Single-visit and first-visit data come from different cohorts and sample types.** The population level inherits the age–dataset confounding.
- **The first-visit distribution uses a linearised approximation, capped at variance 50.**
- **Gaussian log-ratio noise fits zero counts poorly** (see point 6). Zeros are handled with a pseudocount of 1e-4.
- **Treatment labels exist in only two adult datasets.**
