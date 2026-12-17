# Age-aware alarm lines on MIMIC-IV

The [subgroup analysis](MIIV_CLINICAL.md) found that one shared alarm line serves older patients
worse. Patients 80 and over get more false alarms, fewer of their sepsis cases are flagged, and far
fewer are flagged before their first antibiotic. This analysis asks whether a separate alarm line
for each age band closes those gaps, and what each choice costs. It was
[registered](../artifacts/yaib/miiv_age_prereg.json) before any result was computed, and nothing
was retrained.

**The answer: a line per age band can close either the false-alarm gap or the sensitivity gap, not
both.** Each rule passed its registered criterion, and each one widened the other gap. The
before-antibiotic gap for patients 80 and over doesn't close under either rule. That gap comes from
the model ranking older patients less well (AUROC 0.848 at 80+ against 0.870 at 45 to 64), which no
alarm line can change. Closing it needs a model change.

## Results

Every number is averaged over YAIB's 25 MIMIC-IV test runs (63,425 stays, 3,320 septic), with each
stay scored by lines fitted on the other half of its run's test stays. Gaps are against the largest
band, 45 to 64, with Bonferroni-corrected intervals. ✱ marks an interval that excludes zero.

### Patients 80 and over (11,664 stays, 612 septic)

| Rule | False alarms | Sensitivity | Caught before antibiotics |
|---|---|---|---|
| One shared line | 17.1%, gap **+2.8 ✱** | 60.4%, gap **−5.5 ✱** | 12.8%, gap **−8.2 ✱** |
| Equal false alarms per band | 14.9%, gap −0.05 | 56.2%, gap **−11.1 ✱** | 11.2%, gap **−10.6 ✱** |
| Equal sensitivity per band | 19.0%, gap **+5.7 ✱** | 62.6%, gap −0.8 | 14.9%, gap −4.7 |

Gaps are in percentage points. Under equal sensitivity, the before-antibiotic gap's interval
is [−9.0, +0.05], so it only just includes zero.

### Every band, and the whole unit

| Band | Rule | False alarms | Sensitivity | Caught before antibiotics |
|---|---|---|---|---|
| 18 to 44 | shared | 13.6% | 63.9% | 21.3% |
| | equal false alarms | 15.1% | 66.6% | 22.9% |
| | equal sensitivity | 13.6% | 63.2% | 21.7% |
| 45 to 64 | shared | 14.3% | 65.9% | 21.0% |
| | equal false alarms | 15.0% | 67.3% | 21.8% |
| | equal sensitivity | 13.3% | 63.3% | 19.6% |
| 65 to 79 | shared | 15.3% | 62.5% | 23.9% |
| | equal false alarms | 15.1% | 61.8% | 23.5% |
| | equal sensitivity | 16.0% | 63.2% | 24.5% |
| All stays | shared | 15.0% | 63.4% | 20.5% |
| | equal false alarms | 15.0% | 63.3% | 20.6% |
| | equal sensitivity | 15.2% | 63.1% | 20.7% |

- **Equal false alarms costs the unit nothing overall.** Overall sensitivity moves −0.15 points
  [−0.45, +0.24] and the false-alarm budget stays at 15.0%. But it moves alarms from the oldest
  patients to the youngest: patients 80 and over lose 4.3 points of sensitivity [−5.6, −2.8] and
  1.6 points of before-antibiotic catch, while patients 18 to 44 gain 2.7 points.
- **Equal sensitivity costs a little overall.** Overall false alarms rise 0.2 points [+0.06, +0.76].
  Patients 80 and over get 1.9 more points of false alarms [+0.06, +4.7] and gain 2.1 points of
  sensitivity [−1.8, +6.7]. Patients 45 to 64 lose 2.6 points of sensitivity [−5.0, −0.2]. Its
  intervals are wider because each band's line is fitted on its own septic stays, of which a half
  holds only about 60 at 80 and over.

## Registered criteria

| Criterion | Result |
|---|---|
| B1: equal false alarms brings 65 to 79 and 80+ within 1 point of the reference, unflagged | **Passed**: +0.08 [−0.15, +0.24] and −0.05 [−0.27, +0.22] |
| B2: equal false alarms keeps the overall rate at 15% ± 0.5 points | **Passed**: 15.0% |
| C1: equal sensitivity brings 80+ sensitivity within 2 points of the reference, unflagged | **Passed**: −0.8 [−3.6, +2.5] |

The registration also predicted each rule's cost, and both appeared: equal false alarms lowered
sensitivity at 80 and over, and equal sensitivity raised its false alarms.

## What this means for the detector

The choice of rule is a clinical one and is left open. Missing sepsis is usually the costlier error,
which favours equal sensitivity: it brings flagged sepsis at 80 and over up to every other band's
level for about two more false alarms per 100 never-septic patients in that band. Neither rule fixes
the before-antibiotic gap, the largest and most clinically important of the three. That needs the
model to rank older patients better.

**Next, if approved: a model-side fix,** registered separately, such as giving older stays more
weight in training or adding age interactions. It would be judged on AUROC within each band, not
only at an alarm line. It means refitting the 25 MIMIC-IV runs on the worker.

## Method

- **Data.** The 25 saved MIMIC-IV test runs of our model, paired with YAIB's GRU rows exactly as in
  the subgroup analysis. Age bands come from YAIB's cohort and first antibiotics from MIMIC-IV 2.2.
- **Cross-fitting.** Each stay belongs to one of two halves by a hash of its stay id. A run's lines
  are fitted on one half and score the other, in both directions, so no stay is scored by a line it
  helped set. The published shared-line numbers were set on the scored stays themselves. Fitting
  on the other half reproduces them to within 0.1 points.
- **Rules.** *Shared:* 15% of never-septic stays alarm. *Equal false alarms:* 15% of each band's
  never-septic stays alarm. *Equal sensitivity:* each band's sensitivity matches the shared rule's
  overall sensitivity on the fitting half. No band was small enough to fall back to the shared line.
- **Statistics.** Test stays were resampled within each repetition, 1,000 draws. The lines were
  refitted inside every draw, so the intervals include the uncertainty of fitting them. Counts below
  11 are suppressed; the smallest cell here has 421 stays.
- **Code.** [`yaib_miiv_age_thresholds.py`](../backend/ml/scripts/yaib_miiv_age_thresholds.py) and its
  20 synthetic checks, [`verify_yaib_miiv_age_thresholds.py`](../backend/ml/scripts/verify_yaib_miiv_age_thresholds.py),
  which pass on the worker's image. The results are in
  [`miiv_age_results.json`](../artifacts/yaib/miiv_age_results.json). Patient rows never left the
  credentialed worker.
