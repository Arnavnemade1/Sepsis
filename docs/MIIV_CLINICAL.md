# MIMIC-IV: who the model serves, and whether it warns before treatment

On YAIB's MIMIC-IV sepsis benchmark, our model scores an AUROC of 0.860 and beats YAIB's GRU by
+0.025 [0.021, 0.028] on the same patients ([YAIB_BENCHMARK](YAIB_BENCHMARK.md)). That is an
average over every patient and every hour. This analysis asks the two questions clinicians and
reviewers ask next:

1. **Does it work equally across patients?** AUROC, false alarms and sensitivity by race, sex and
   age. The earlier [subgroup audit](SUBGROUP_AUDIT.md) covered age and sex on CinC 2019, which
   records no race; MIMIC-IV does.
2. **Does it warn before treatment starts?** A model can score well by noticing that clinicians
   already suspect sepsis. Scoring only the hours before the first antibiotic removes that credit.

## Results

All 25 test runs, 63,425 ICU stays (3,320 septic), paired with YAIB's GRU on identical rows.
Intervals are 95% from 1,000 stay resamples; gaps between groups use Bonferroni-corrected
intervals. Aggregates: [`artifacts/yaib/miiv_clinical_results.json`](../artifacts/yaib/miiv_clinical_results.json).

### In one paragraph

Our model still beats YAIB's GRU when it gets no credit for care that has already started:
**AUROC 0.842 against 0.821 before the first antibiotic, +0.022 [0.016, 0.027]**, so the
registered claim holds. It also beats the GRU in every race, sex and age group. Accuracy is not
equal across ages: patients 65 and over are ranked less well and get more false alarms, and
patients 80 and over are caught less often. No accuracy gap by race is flagged, and none by sex.
The hardest number is the early one: at the 15% alarm budget, only **20.5%** of septic stays are
flagged before their first antibiotic (the GRU: 16.4%).

### Before treatment

| | Our model | YAIB's GRU | Ours minus GRU |
|---|---|---|---|
| AUROC, all hours | 0.860 | 0.836 | +0.025 [0.021, 0.028] |
| **AUROC, hours before the first antibiotic** | **0.842** [0.830, 0.854] | 0.821 [0.809, 0.831] | **+0.022 [0.016, 0.027]** |
| Septic stays alarmed at any time (15% false-alarm budget) | 63.4% | 58.5% | |
| **Septic stays alarmed before their first antibiotic** | **20.5%** [19.3, 21.8] | 16.4% [15.3, 17.5] | |

Removing the hours after treatment starts costs our model 0.018 AUROC and the GRU 0.015, so most
of the ranking does not come from noticing treatment. But early warning in this cohort is hard
to measure and hard to achieve. 71% of stays have a recorded antibiotic, and 20% of all stays
got their first antibiotic before ICU admission, leaving no ICU hours before treatment at all.
A septic stay counts as caught early only if an alarm fired before an antibiotic any clinician
gave, so 20.5% is a floor set partly by how fast clinicians already act. It is still the number a
hospital would care about, and it is reported as it came out.

### By group

AUROC for both models, and our model's false-alarm rate and sensitivity at the 15% budget. A
flag means the gap to the reference group (marked ref) survives Bonferroni correction.

| Group | Stays (septic) | AUROC, ours | AUROC, GRU | Ours minus GRU | False alarms, ours | Sensitivity, ours |
|---|---|---|---|---|---|---|
| **Race** | | | | | | |
| White (ref) | 43,388 (2,187) | 0.863 | 0.837 | +0.026 [0.022, 0.030] | 14.9% | 62.9% |
| Black | 6,993 (298) | 0.855 | 0.840 | +0.015 [0.003, 0.026] | 13.6% (flag, lower) | 62.7% |
| Hispanic or Latino | 2,474 (118) | 0.856 | 0.840 | +0.016 [−0.001, 0.033] | 13.2% (flag, lower) | 60.0% |
| Asian | 1,878 (91) | 0.826 | 0.804 | +0.022 [0.003, 0.039] | 13.5% | 54.2% |
| Other or multiple | 2,342 (132) | 0.879 | 0.857 | +0.023 [0.006, 0.038] | 13.8% | 63.0% |
| Unknown or declined | 6,350 (494) | 0.847 | 0.819 | +0.028 [0.020, 0.036] | 19.0% (flag, higher) | 68.5% (flag, higher) |
| **Sex** | | | | | | |
| Male (ref) | 35,170 (1,881) | 0.859 | 0.836 | +0.023 [0.019, 0.027] | 14.8% | 63.3% |
| Female | 28,255 (1,439) | 0.862 | 0.836 | +0.027 [0.022, 0.031] | 15.2% | 63.6% |
| **Age** | | | | | | |
| 18–44 | 9,050 (421) | 0.879 | 0.858 | +0.021 [0.014, 0.028] | 13.6% | 63.9% |
| 45–64 (ref) | 22,439 (1,179) | 0.870 | 0.844 | +0.026 [0.021, 0.032] | 14.3% | 65.9% |
| 65–79 | 20,272 (1,108) | 0.851 (flag, −0.019) | 0.826 | +0.025 [0.019, 0.030] | 15.3% (flag, +1.1) | 62.5% |
| 80+ | 11,664 (612) | 0.848 (flag, −0.022) | 0.823 | +0.025 [0.017, 0.031] | 17.1% (flag, +2.8) | 60.4% (flag, −5.6) |

What this says:

- **Age is the real disparity.** Patients 80 and over get 2.8 more false alarms per 100
  never-septic stays than patients 45–64, and 5.6 fewer septic stays caught per 100. This repeats
  the CinC 2019 [subgroup audit](SUBGROUP_AUDIT.md), where patients 80 and over also absorbed the
  most false alarms, now on a second database. The GRU shows the same pattern (AUROC 0.823 at
  80+ against 0.844 at 45–64), so it is not specific to our model.
- **No accuracy gap by race is flagged.** The race flags are on alarm rates: Black and Hispanic
  or Latino patients get fewer false alarms than White patients. Patients whose race is unknown
  or declined get both more false alarms and more catches. That group is likely sicker on
  arrival, which raises both. These are associations, not causes.
- **Asian patients have the widest interval** (91 septic stays). Their point estimates are the
  lowest (AUROC 0.826, sensitivity 54.2%), but nothing is flagged, and that is a statement about
  sample size, not proof of equal performance.
- **Ours beats the GRU in every group**, with intervals above zero everywhere except Hispanic or
  Latino patients (+0.016, interval touching zero).

### What follows

[Age-aware alarm lines](MIIV_AGE_THRESHOLDS.md) were the first attempt at the age gap. A line per
age band closes the false-alarm gap or the sensitivity gap, but not both, and neither closes the
before-antibiotic gap at 80 and over, which needs a model that ranks older patients better. The early-catch
rate (20.5%) is the number to improve for clinical use, and the first that a silent-mode pilot
would measure for real.

## Method

Registered in [`artifacts/yaib/miiv_clinical_prereg.json`](../artifacts/yaib/miiv_clinical_prereg.json)
before any of it was computed. Nothing is refitted: the analysis reads the 25 MIMIC-IV test runs
already saved for our model and for YAIB's GRU, pairs them row by row, and adds three things from
the MIMIC-IV tables: race from hospital admissions, age and sex from YAIB's cohort, and the first
antibiotic of each stay, from ICU antibiotic administrations and antibiotic prescriptions in the
same hospital admission.

- **AUROC** is each run's hourly AUROC averaged over the 25 runs, with test stays resampled within
  each repetition (1,000 draws), the statistic of the benchmark's paired comparisons.
- **Alarms** are set per run at a fixed budget: the threshold lets 15% of never-septic stays alarm
  at least once. The false-alarm rate and the sensitivity are then read per group.
- **Before treatment** keeps only the hours that end at or before the first antibiotic. Our model
  is called better there only if the paired interval against the GRU is above zero.
- **Subgroups** are compared with the largest group in each cut. A gap is flagged only when its
  Bonferroni-corrected interval excludes zero.
- **Release:** race, ICU times and antibiotics come from MIMIC-IV 2.2, the release YAIB's cohort
  was built from. The first launch read 3.1 and stopped on its own guard: 620 of the 63,425 cohort
  stays have no ICU stay there, because stay ids changed between releases. The four tables were
  fetched from PhysioNet with their checksums verified, and the change was recorded in the
  registration before any result.
- **Privacy:** patient rows stay on the worker. Only aggregates leave it, and any count below 11
  is suppressed.

`python -m backend.ml.scripts.verify_yaib_miiv_clinical` checks the code on synthetic runs with
known answers: the AUROC and paired difference match the benchmark's tool exactly, the alarm
budget holds, the before-antibiotics filter keeps the right rows, small groups are suppressed, a
planted gap is flagged and an absent one is not.
