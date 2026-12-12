# Crossover mechanisms: Claude's proposal

> **Written by Claude (AI), not part of the user's own design.** The script, the model choices and
> every parameter that isn't read from `results/dupavg/age_groups/linear_K/` were chosen by Claude.

## The question
The poster model (LV with K changing linearly with age) reproduces the SA→PA shift, but K is fed in
from the data. These simulations ask a different question: **which biological stories could produce
the crossover, and what would each one predict that the others don't?**

## How it works
- **Script:** [simulate_crossover_mechanisms.py](simulate_crossover_mechanisms.py). It runs in about 7 minutes:

  ```
  CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/crossover_mechanisms/simulate_crossover_mechanisms.py
  ```

- **Outputs:** in `output/` in this folder (kept apart from your `results/`):
  - `fig1_example_patients.png`, `fig2_signatures.png`
  - `calibration.csv`, `signatures.csv`, `band_fit.csv`, `flips_by_band.csv`, `eradication.csv`, `treatment_flips_data.csv`
- **Cohorts:** each model simulates 800 patients from birth to age 50.
- **Shared by every model:**
  - growth rates from the single-species stretches (r_s 8.1, r_p 7.1 per year)
  - multiplicative noise
  - SA seeding from birth
  - PA arriving in random pulses (about once a year)
  - moderate treatment:
    - anti-PA courses when PA is detected at a quarterly visit
    - broad courses at exacerbations, which become more frequent with age
  - sampling at the data's own sample ages, with observation noise
- **Tuning:** each model has 2 free parameters, tuned to just 4 numbers: the observed mean PA share
  D = P/(S+P) in the bands <1, 1–18, 18–30 and 30+ (0.19, 0.37, 0.82, 0.85). The poster model used
  the same information.
- **Predictions:** everything else is a prediction that was never used for tuning.

| | Mechanism | Story | Free parameters (fitted) |
|---|---|---|---|
| M0 | drifting K (poster) | host environment drifts with age, competition fixed | none (K lines and alphas from the poster fit) |
| M1 | priority effect | whoever is established keeps the airway; PA needs a window | a = 1.00 (lower bound), lam = 20/y (upper bound) |
| M2 | PA adapts in host | acute PA turns into antibiotic-tolerant chronic PA that out-competes SA | mu = 8.5, a_c = 1.16 |
| M3 | toxin threshold | PA kills SA once dense (quorum sensing) | delta = 2.8, alpha_ps → 0 |
| M4 | environment feedback | airway damage favours PA; PA causes damage | g = 2.5, c = 0.02 (≈ no feedback) |

## Results

| | M0 drift (poster) | M1 priority | M2 adaptation | M3 toxin | M4 env. feedback | Data |
|---|---|---|---|---|---|---|
| **Tuning error** (sum sq., 4 bands) | 0.198 | 0.806 | **0.047** | 0.158 | **0.035** | |
| Band D <1 / 1–18 / 18–30 / 30+ | .02/.27/.46/.68 | .21/.19/.21/.22 | .01/.36/.69/.83 | .05/.67/.69/.69 | .01/.36/.84/.84 | .19/.37/.82/.85 |
| Median crossover age | 27.5 | (71% never) | 14.5 | 2.5 | 15.5 | |
| Spread of crossover age (IQR, years) | 5 | 24 | **17** | 2 | **2** | |
| Never cross by 50 | 0% | 71% | 9% | 0% | 0% | |
| PA dominant again 1 y after eradication | 15% | 1% | **97%** | 61% | 81% | |
| Anti-SA prophylaxis 0–3 y: shift in crossover | 0 | (−24) | **−10 y** | −1 | 0 | |
| Visit-to-visit flip fraction | 0.15 | 0.06 | **0.008** | 0.10 | 0.03 | **0.11** |
| Flip fraction, treatment off | 0.13 | 0.14 | 0.005 | 0.04 | 0.01 | |

### What this says
1. **Two stories reproduce the age pattern well: M2 (PA adapts in the host) and M4 (environment).**
   Priority effects (M1) and a toxin switch (M3) can't. M1 fell back to neutral competition, its
   bistability gone. M3's toxin fit made PA take over within the first few years.
2. **M4 fits because of its age drift, not its feedback.**
   - Allowed to choose, the fit sets the PA→damage feedback to about 0 (c = 0.02).
   - Switching feedback off entirely gives the same error (0.035).
   - Feedback alone can't start the switch: in a healthy airway PA can't establish.

   So M4 is the poster's drifting-K model again, with a named cause (disease progression). The data
   give no evidence for the feedback loop.
3. **M2 and M4 match the same 4 numbers but predict very different patients** (Fig 2B, D, E):
   - **Spread of crossover age.** M4 makes everyone cross at about 15 ± 1, because every patient
     runs on the same clock. M2 spreads it from early childhood to never (9%), because adaptation is
     a chance event. Clinically, the age of chronic PA varies a lot between patients, which fits M2's
     spread better.
   - **Eradication.** In M2 PA is back within a year in almost every patient, since the adapted form
     is tolerant. In M0 it comes back slowly.
   - **Anti-Staph prophylaxis in early childhood.** M2 brings PA about 10 years earlier. M0 and M4
     predict no change. This is a real clinical debate: anti-staphylococcal prophylaxis in CF infants
     has been linked to earlier PA in some studies. Check the literature (e.g. the cephalexin
     prophylaxis trial and the Cochrane review) before citing.
4. **No model gets the flipping right.** The data flip dominance in 11% of consecutive visit pairs
   (18% in infants, 6–8% in adults):
   - The models that fit the age pattern best (M2, M4) flip far too rarely (1–3%). Once PA takes
     over, it stays.
   - Only M0, with S and P close to each other for decades, flips as often as the data. That makes
     it the worst at the age pattern.
   - Something is missing. Candidates are: real coexistence in adults, more sampling noise than
     assumed (sputum is patchy), or treatment stronger than assumed.
5. **Treatment and flips.** In the models, treatment adds flips mainly where the switch is decisive
   (M3, M4). In M0 and M1, noise alone already flips. In the data, the two datasets that record
   clinical state (PRJEB36034, PRJNA423040, both adult) show:

   | Visit pair | Pairs | Flip fraction |
   |---|---|---|
   | includes a treatment or exacerbation visit | 361 | 5.3% |
   | both visits stable / baseline | 291 | 3.4% |

   Fisher exact p = 0.34. This points the right way but isn't significant. The infant flips (the
   largest share) have no treatment labels, so they can't be checked.

### Caveats (please read before using any of this)
- **Most numbers are Claude's assumptions:** the treatment intensities, noise levels, M1–M4's
  carrying capacities and fixed alphas, PA arrival rate and inoculum. The *direction* of each
  signature is robust to these; the exact numbers (crossover ages, percentages) are not.
- **The tuning is weak.** Two free parameters fitted to four numbers means a good fit says little.
  The predictions are the point, not the fit.
- **No model reproduces the infant band** (data D = 0.19 under age 1). Infant nasal swabs at tiny
  biomass are probably a sampling phenomenon none of these mechanisms covers.
- **M0 here isn't exactly the poster model.** It adds noise and treatment, and uses the stretch r
  instead of the co-infected refit r, so its band fit is worse than the deterministic poster version.

## Suggested use
- **Poster:** at most one sentence or small panel. "A drifting environment and within-host PA
  adaptation both reproduce the transition; they predict different spreads of crossover age and
  different responses to eradication and prophylaxis."
- **Next stage:** test M2 vs M4 against data that can tell them apart:
  - age at first chronic PA in a pediatric cohort (how spread out is it?)
  - PA return after eradication therapy
  - mucoid / adapted PA markers over time since first PA
