# Stage-structured (juvenile–adult) competition model: Claude's proposal

> **Written by Claude (AI) at the user's request.** It tries the 4-ODE model from the user's screenshot. The
> script, the CF interpretation and the analysis are Claude's.

## The model
```
dJ1/dt = b1 A1 − m1 J1 − (dJ1 + a12 A2) J1        J = juveniles, A = adults; 1 = SA, 2 = PA
dA1/dt = m1 J1 − (dA1 + c1 A1) A1                 b births, m maturation, d deaths, c adult crowding
dJ2/dt = b2 A2 − m2 J2 − (dJ2 + a21 A1) J2        a12 = PA adults acting on SA juveniles
dA2/dt = m2 J2 − (dA2 + c2 A2) A2                 a21 = SA adults acting on PA juveniles
```

**Where it comes from:** the standard juvenile–adult (stage-structured) competition model of population
ecology. It's the continuous-time version of stage-structured matrix models (Leslie/Lefkovitch). Coexistence
with stage-specific competition is analysed in theory papers on competitors with complex life cycles; Loreau &
Ebenhöh 1994 and Moll & Brown 2008 (*American Naturalist*) are the usual references, and de Roos & Persson's
2013 book is the full treatment. These citations are from memory, so check them before citing. The model is
generic ecology, not taken from CF research.

**Reading it for bacteria:** bacteria have no juveniles. The closest CF reading is:
- **J:** newly arrived, planktonic or acute cells.
- **A:** established, biofilm or chronic cells.
- **b:** shedding from the biofilm. **m:** establishment.
- **a_ij:** an established population blocking or killing the other species' newcomers (niche pre-emption, toxins).

That's close to the "PA adapts in host" model (M2) in `crossover_mechanisms/`.

**Run it** (about 2.5 minutes on 14 cores):

```
CF_DATA=processed/clean/pa_sa_fit_dupavg.csv CF_RESULTS=results/dupavg python claude_proposals/stage_structured/stage_structured.py
```

**Outputs:** in `output/`:
- `invasion_map.png`, `example_infection.png`, `fit_trajectories.png`
- `fit_starts.csv`, `fit_summary.csv`, `run.log`

## A. What "breaks the rule" means (invasion_map.png)
- **The LV rule:** two competitors coexist only if each limits itself more than it limits the other.
- **In this model the forces act on different stages.** Self-limitation (c) acts on adults; competition between species (a) acts only on the other species' juveniles.
- **Invasion condition:** a rare species invades when its newcomers survive to adulthood often enough:

  R_i = b_i m_i / ((m_i + dJ_i + a_ij A_j*) dA_i) > 1

- **With the same life history for both species** (b = 6, m = 3, dJ = 1, dA = 0.5, c = 8), they coexist for any a up to **64**, eight times the self-crowding c. A naive LV reading would put the boundary at a = c.
- **Why:** a species whose newcomers are suppressed keeps going as long as its long-lived adults keep producing more. Competition aimed at one stage is much weaker than competition aimed at the whole population.
- **Caveat:** a and c act on different stages, so "8×" compares numbers with different meanings.

## B. Example (example_infection.png)
SA establishes first and PA arrives at t = 4. Established PA takes over, and SA persists at a lower level. The
right panel shows the same run as totals, which is all 16S can see: the juvenile/adult split is invisible.

## C. Fit to your data
The fit uses the same 75 co-infected patient trajectories as the poster fit (798 scored samples), observing
only S = J1 + A1 and P = J2 + A2. There are 13 free parameters: 12 rates plus the starting juvenile fraction.
I ran 30 random starts, and 15 for a constant-parameter LV fitted the same way.

| Model | Free parameters | Best SSE | S\* / P\* |
|---|---|---|---|
| Poster LV (linear K by age, r fixed, 2 alphas fitted) | 2 | 110.44 | changes with age |
| LV, constant parameters, all fitted | 6 | 94.64 | 0.145 / 0.288 |
| Stage-structured | 13 | **93.99** | 0.214 / 0.446 |

1. **The stage model fits no better than plain LV.** It uses 13 parameters to reduce error by 0.65 (less than 1%) compared with LV's 6. Any information criterion prefers LV.
2. **Its parameters aren't identifiable.** The five best starts (SSE 94–106, within about 13% of each other) disagree completely:

   | | a12 (PA → SA newcomers) | a21 (SA → PA newcomers) |
   |---|---|---|
   | Range across the five best starts | 0 to 11.8 | 0 to 50 |

   Several parameters sit on their bounds (b1 = 20, dJ1 = 10, c1 = 20). Only 1 of 30 starts reached the best fit, so the error surface is rugged.
3. **Even plain LV, given all its parameters, sets competition to zero.** The best constant LV has a_sp = a_ps = 0. Each patient just relaxes toward K_s = 0.145 and K_p = 0.288, which are roughly the average SA and PA levels. This is the same finding as before, now seen without age in the model: these trajectories carry no detectable competition signal.
4. **Why the stage model can't help here:** 16S measures totals only. The juvenile/adult split, the part that makes the model interesting, is never observed. So extra parameters just make the fit more flexible.

## Verdict
- **As theory, it's useful.** It shows how competition aimed at one stage (established cells blocking newcomers) can allow coexistence where LV predicts exclusion. That's a real, plausible mechanism for SA and PA in CF airways.
- **Fitted to your data, it's not useful.** It has twice LV's parameters, no better fit, and parameters the data can't pin down.
- **To make it testable** you'd need data that separates the stages: planktonic vs biofilm counts, mucoid vs non-mucoid PA, or SA small-colony variants, measured over time.
- **For a poster or write-up,** it fits best as a "future directions" mechanism next to M2 (PA adapts in host).
