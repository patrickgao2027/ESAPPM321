# 4. Results

All results use the fitted parameters in Table X (K_s(t) = 0.534 − 0.00627t, K_p(t) = 0.283 + 0.00843t, r_s = 1.39/yr, r_p = 1.04/yr, α_sp = 0.258, α_ps = 0.350), where t is age in years. The data are the 2,590 duplicate-averaged samples from 263 patients.

## 4.1 Carrying capacities change in opposite directions with age

The SA carrying capacity goes down with age and the PA carrying capacity goes up (Fig. [fig2_K_by_age]). At age 0.1, K_s = 0.533 and K_p = 0.284, so SA can reach almost twice the relative abundance PA can. The two lines cross at **17.1 years**. After that, PA has the larger carrying capacity, and by age 40 K_p (0.620) is more than twice K_s (0.283).

## 4.2 The coexistence equilibrium is stable at every age in the data

The fitted competition coefficients are weak (α_sp·α_ps = 0.090 < 1), so the coexistence point E* is a stable node whenever both of its coordinates are positive. Table Y gives E* and the Jacobian eigenvalues at several ages. Both eigenvalues are real and negative from infancy through age 50. That means trajectories go straight to the equilibrium without spiraling or oscillating. S* stays positive until about **age 54.6**, which is the oldest age in the co-infected trajectories used for fitting (the oldest sample in the full dataset is 55.1 years). Past that age E* leaves the feasible region and the PA-only state E_P takes over. α_sp ended up exactly at this limit during fitting, so we report it as an upper bound and not a precise estimate.

| Age (y) | K_s | K_p | S* | P* | PA share P*/(S*+P*) | Eigenvalues |
|---|---|---|---|---|---|---|
| 0.1 | 0.533 | 0.284 | 0.506 | 0.107 | 0.17 | −1.36, −0.34 |
| 5 | 0.502 | 0.325 | 0.460 | 0.164 | 0.26 | −1.35, −0.45 |
| 10 | 0.471 | 0.367 | 0.414 | 0.222 | 0.35 | −1.32, −0.53 |
| 15 | 0.440 | 0.409 | 0.367 | 0.281 | 0.43 | −1.29, −0.58 |
| 19.1 | 0.414 | 0.444 | 0.329 | 0.329 | 0.50 | −1.26, −0.61 |
| 25 | 0.377 | 0.493 | 0.274 | 0.397 | 0.59 | −1.21, −0.63 |
| 30 | 0.346 | 0.536 | 0.228 | 0.456 | 0.67 | −1.17, −0.63 |
| 40 | 0.283 | 0.620 | 0.135 | 0.573 | 0.81 | −1.09, −0.53 |
| 50 | 0.220 | 0.704 | 0.042 | 0.689 | 0.94 | −1.05, −0.24 |

The single-species points E_S = (K_s, 0) and E_P = (0, K_p) are saddles at every age in the data, because K_p > α_ps·K_s and K_s > α_sp·K_p. This means a patient who carries only one species is pushed toward coexistence as soon as the other species shows up. The extinction point E_0 is always an unstable node (Fig. [fig9_phase_portraits_by_age]).

## 4.3 The model reproduces the SA → PA transition

The equilibrium moves from SA-dominant to PA-dominant. S* = P* at **19.1 years**, which is where (1 + α_ps)K_s = (1 + α_sp)K_p (Fig. [fig3_equilibrium]). Competition pushes this crossover about two years later than the K-line crossing (17.1 y), because PA suppresses SA less strongly (α_sp = 0.258) than SA suppresses PA (α_ps = 0.350).

Next we simulated the time-varying model forward from 78 initial conditions covering the feasible (S₀, P₀) plane (a 12 × 12 grid with S₀ + P₀ ≤ 1), starting at several ages (Fig. [fig4_poster_simulation]):

- **Starting at age 10 or younger:** all 78 runs crossed from SA to PA dominance, at a median age of **20.8 years** (range 20.5–21.4). The crossover age barely depends on where a run starts, because trajectories reach the equilibrium within a median of 2.7 years (90th percentile ≈ 10 years) and then follow it as it moves with age.
- **Starting at age 15 or older:** some runs already begin PA-dominant and stay that way (22 of 78 at age 15, 37 of 78 at age 20). No run ended with SA dominant.

The simulated crossover around age 20 agrees with registry data, where SA prevalence peaks near age 17 and PA becomes more common after age 18 (CFF Patient Registry, 2025).

## 4.4 Comparison with observed data

**PA share by age band.** Table Z compares the observed mean PA share, P/(S+P), with the model's prediction in each age band (Fig. [fig5_pa_share]). The model matches infants, children and adults over 30 closely. It underestimates the 18–30 band (0.59 vs 0.81), where the observed transition happens faster than the model's gradual drift. Keeping K(t) but setting both α to 0 gives a worse fit for infants (0.35 vs 0.19) and for adults over 30 (0.69 vs 0.85). So the competition terms improve the age-band fit.

| Age band | n samples | Observed PA share | Model | K(t) only, α = 0 |
|---|---|---|---|---|
| < 1 | 540 | 0.19 | 0.18 | 0.35 |
| 1–18 | 135 | 0.37 | 0.40 | 0.46 |
| 18–30 | 528 | 0.81 | 0.59 | 0.57 |
| 30+ | 432 | 0.85 | 0.82 | 0.69 |

**Which species dominates.** We labeled each sample as SA- or PA-dominant and compared the model's prediction with the observed label (Fig. [fig6_dominance_confusion]). Across the 1,635 samples containing SA or PA, the model reached a balanced accuracy of **0.81**. Always guessing the more common species gives a balanced accuracy of 0.50. The model correctly identified 84% of PA-dominant samples and 79% of SA-dominant ones. Co-infected samples are harder (n = 363; balanced accuracy 0.66), because both species are present and the observed dominance changes more from visit to visit. The no-competition model scored about the same on this measure (balanced accuracy 0.82), so dominance accuracy comes mostly from the age-dependent carrying capacities.

**Population trend.** Within patients, PA share rises with age (Spearman ρ = 0.45, p < 10⁻¹¹, 212 patients). This holds in co-infected samples too (ρ = 0.33, p = 0.001). That supports the population-level drift the model predicts.

**Individual trajectories.** The model is weak at predicting individual visits. R² against the mean was 0.05 on all trajectories (75 patients) and −0.10 on co-infected trajectories (45 patients). That is below the R² of simply using each age band's mean (0.23 and 0.20). Observed abundances jump a lot between visits, for example because of antibiotics and sampling noise, which the model does not include. So the model describes the age-dependent population pattern well but not individual patients' visit-to-visit changes. This matches its purpose as a population-level model.

## 4.5 Summary of results

1. Carrying capacities shift with age: K_s decreases, K_p increases, and they cross at 17.1 years.
2. With the fitted α, stable SA–PA coexistence is predicted at every age from 0 to about 54.6 years.
3. The coexistence equilibrium moves from SA- to PA-dominant at 19.1 years. Simulated patients cross at about 20.8 years, consistent with registry data.
4. The model reproduces the observed PA share in three of four age bands and identifies the dominant species well (balanced accuracy 0.81). It does not predict individual visits.
