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

## Status

Registered, verified on synthetic data, and running on the AWS worker. Results will replace this
section, flagged or not.

The first launch stopped on its own guard, with no result: 620 of the cohort's 63,425 stays have
no ICU stay in the MIMIC-IV 3.1 tables, because YAIB's cohort was built from MIMIC-IV 2.2 and
stay ids changed between releases. Rather than drop them, the analysis now reads the four tables
it needs from 2.2, checksum-verified from PhysioNet. The amendment is recorded in the registration
before any result.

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
- **Privacy:** patient rows stay on the worker. Only aggregates leave it, and any count below 11
  is suppressed.

`python -m backend.ml.scripts.verify_yaib_miiv_clinical` checks the code on synthetic runs with
known answers: the AUROC and paired difference match the benchmark's tool exactly, the alarm
budget holds, the before-antibiotics filter keeps the right rows, small groups are suppressed, a
planted gap is flagged and an absent one is not.
