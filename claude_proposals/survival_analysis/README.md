# Survival (time-to-event) analysis: Claude's proposal

> **Written by Claude (AI), not part of the user's own design.** Outputs are in `output/` inside this folder,
> kept apart from the user's `results/`.

## The question
Does one species change how fast the other is **acquired** or **lost**? Does treatment make dominance flip?
This is how the CF literature usually studies PA acquisition, and it handles censoring and irregular visits properly.

## Setup
- **Time scale:** age, from birth.
- **Entry:** patients count only from their first visit (left truncation).
- **Events:** recorded at the visit where they're first seen.
- **Covariates:** taken from the **previous** visit (lagged).
- **Presence:** genus relative abundance > 1%. All samples are kept.
- **Models:** Cox regression (statsmodels `PHReg`, Efron ties, dataset strata). 95% CIs and p-values come from a 300-replicate **patient bootstrap**; naive p-values are also in the CSV.
- **Data:** `processed/clean/pa_sa_fit_dupavg.csv`.

**Run it** (about 50 minutes, almost all bootstrap):

```
CF_DATA=processed/clean/pa_sa_fit_dupavg.csv python claude_proposals/survival_analysis/fit_survival.py
```

**Outputs** (`output/`):
- `hazard_ratios.csv`: every analysis, with risk-set and event counts
- `weibull_infants.csv`
- `fig1_infant_first_pa.png`, `fig2_hazard_ratios.png`

## Results

### A. First PA detection in infants (41 PA-free at entry, 29 events)
**Competition predicts HR < 1** (SA slows PA acquisition).

| Model | HR | 95% CI | p |
|---|---|---|---|
| SA present at the previous visit | 1.74 | 0.87–4.82 | 0.22 |
| log10 SA abundance | 1.30 | 0.89–2.22 | 0.24 |
| PA threshold 5% (18 events) | 2.20 | 0.82–11.3 | 0.23 |
| PA threshold 10% (13 events) | 2.96 | 0.80–8.54 | 0.09 |
| Persistent PA, 2 visits in a row (14 events) | 0.87 | 0.27–3.31 | 0.83 |

**Interval-censored Weibull, SA at the first visit:**
- time ratio 0.52 (0.08–3.37), equivalent to HR 1.36
- median age of first detection: 0.07 y with SA at the first visit, 0.13 y without

### B. First PA, all patients pooled, stratified by dataset (130 patients, 56 events)
HR 1.49 (0.84–3.52), p = 0.27.

### C. Transitions (recurrent, every interval counted)

| Hazard | Competition predicts | Infants | Adults | All (by dataset) |
|---|---|---|---|---|
| PA acquisition, given SA | < 1 | **1.74 (1.19–2.87), p = 0.025** | 0.57 (0.08–4.5) | 1.42 (0.96–2.53) |
| PA loss, given SA | > 1 | 1.29 (0.67–2.27) | 1.92 (0.39–8.9) | 1.45 (0.86–2.37) |
| SA acquisition, given PA | < 1 | 0.82 (0.53–1.35) | 1.31 (0.37–5.3) | 0.91 (0.58–1.45) |
| SA loss, given PA | > 1 | 0.95 (0.55–1.44) | 2.35 (0.32–15.9) | 1.05 (0.61–1.49) |

### D. Dominance switches vs treatment or exacerbation visits (adults, PRJEB36034 + PRJNA423040)

| Switch | Events | HR | 95% CI | p |
|---|---|---|---|---|
| SA → PA | 22 | 0.73 | 0.10–3.31 | 0.87 |
| PA → SA | 17 | 1.80 | 0.51–7.46 | 0.66 |
| Any switch | 39 | 1.28 | 0.52–2.56 | 0.55 |

## What it says
1. **No evidence that SA protects against PA acquisition.** Every estimate of the "SA protects" effect points the *other* way (HR > 1), except persistent PA in infants and the adult estimate, both with huge intervals.
2. **The one clear result runs against competition.** In infants, PA is detected *more* often after a visit where SA was present: HR 1.74 (1.19–2.87).
   - The likeliest reason is **detection, not biology**. Samples with SA usually carry more bacterial DNA, which makes a 1% PA signal easier to pick up.
   - A **shared cause** is also possible: a more inflamed or more colonised airway favours both species.
   - This matches the "PA loss" estimates above 1. Both species turn on and off together more than they push each other out.
3. **No sign that PA drives SA out.** SA loss and SA acquisition given PA sit at about 1 in infants and in the pooled data. The adult intervals are too wide to say anything.
4. **Treatment doesn't detectably cause dominance flips.** The any-switch HR is 1.28 with a wide interval (0.52–2.56). This agrees with the earlier visit-pair check (5.3% vs 3.4%, p = 0.34). The data can neither confirm nor rule out the idea; there are only 39 switch events.
5. **Ages 1–18 add almost nothing.** There are only about 10 first-PA events in that range.

## How this fits with the other models
| Approach | Competition finding |
|---|---|
| LV (poster) | imposed, not identifiable |
| Replicator / combined | a weak stabilising pull within patients, fits coexistence |
| **Survival** | **no sign that either species slows the other's acquisition or speeds the other's loss; the infant signal goes the opposite way and is probably a detection effect** |

Together: these data show no direct sign of SA and PA pushing each other out. What they show is an age and host-environment shift, plus noisy co-occurrence.

## Caveats
- **"PA detected" means more than 1% of 16S reads**, not culture-confirmed infection. That's why 29 of 41 infants "acquire" PA in their first year.
- **Events happen between visits.** The Cox models record them at the visit (the Weibull model handles the interval properly).
- **Treatment is confounded by indication**, and treatment labels exist in only two adult datasets.
- **Many hazard ratios were tested** (21). With that many tests, one p ≈ 0.025 could be chance.
- **No adjustment for sequencing depth or total bacterial load.** That's exactly what would settle the detection explanation for the infant result.
