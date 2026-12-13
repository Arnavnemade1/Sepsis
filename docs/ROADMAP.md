# Roadmap: from a benchmark win to a hospital

AegisOS now beats every model published on the field's public ICU sepsis benchmark, on both
US databases it covers, including the benchmark authors' best model rerun on the same patients ([YAIB_BENCHMARK](YAIB_BENCHMARK.md)).
That shows the model ranks patients well. It doesn't yet show that it works at a new hospital,
serves every patient group equally, warns before treatment starts, or helps clinicians without
burying them in alerts. This plan is the work that answers those questions, in order.

Model-level ideas with their own success criteria live in
[ALGORITHM_ROADMAP](ALGORITHM_ROADMAP.md). The benchmark sweep is in
[YAIB_SWEEP_PLAN](YAIB_SWEEP_PLAN.md).

## Where we stand

| Done | Open |
|---|---|
| 0.808 AUROC on YAIB eICU sepsis over 25 runs; +0.041 [0.038, 0.044] paired over YAIB's GRU, higher on 25 of 25 | The Forge blend on MIMIC-IV |
| 0.860 AUROC on YAIB MIMIC-IV sepsis, eICU recipe untuned; +0.025 [0.021, 0.028] paired over YAIB's GRU, higher on 25 of 25 | The other 20 YAIB benchmarks |
| 0.846 AUROC for the ICU detector on 8,062 unseen patients | 0.68–0.70 at a hospital the model wasn't trained on |
| Calibration ECE 0.003 for the shipped detector | Only 20.5% of septic stays alarmed before their first antibiotic |
| MIMIC-IV by race, sex and age, and before treatment: +0.022 over YAIB's GRU before the first antibiotic, ahead in every group ([MIIV_CLINICAL](MIIV_CLINICAL.md)) | Patients 65 and over ranked less well, 80 and over get more false alarms and fewer catches |
| Age and sex audit: discrimination flat, alarm burden uneven ([SUBGROUP_AUDIT](SUBGROUP_AUDIT.md)) | The uneven alarm burden is measured, not fixed |
| Paging OS replay on held-out stays ([SYSTEM_REPLAY](SYSTEM_REPLAY.md)) | Alert burden in a live clinical workflow |

## 1. Finish the benchmark sweep

Take the same method to every task and database YAIB publishes: 22 benchmarks across eICU,
MIMIC-IV, HiRID and AUMCdb, covering sepsis, mortality, acute kidney injury, kidney function
and length of stay ([YAIB_SWEEP_PLAN](YAIB_SWEEP_PLAN.md)).

- **Done:** both sepsis benchmarks, eICU and MIMIC-IV, beaten paired against YAIB's GRU.
- **Next:** ICU mortality on eICU and MIMIC-IV, the cheapest new task, followed by acute
  kidney injury, kidney function and length of stay.
- **Then:** HiRID and AUMCdb once access is granted. These are European hospitals, so they
  also test the model in other countries.

Every registered benchmark is published, including losses.

## 2. Close the clinical evidence gaps

These are the questions clinicians and reviewers asked, and each is a registered analysis with
its bar set before it runs.

- **Alerts before treatment. Done on MIMIC-IV.** Before the first antibiotic, AUROC 0.842 against
  the GRU's 0.821 (+0.022 [0.016, 0.027]). At the 15% false-alarm budget, 20.5% of septic stays
  are alarmed before their first antibiotic ([MIIV_CLINICAL](MIIV_CLINICAL.md)). Next: raise that
  early-catch rate, which is the number a hospital would feel.
- **Results by race. Done on MIMIC-IV.** No accuracy gap by race survives correction, and the
  model beats the GRU in every group. Asian patients (91 septic stays) need a larger sample to say
  more. Next: repeat on eICU.
- **Fix the age gap.** Both the CinC audit and MIMIC-IV find patients 80 and over get more false
  alarms; on MIMIC-IV they are also caught less often and ranked less well. Test age-aware
  thresholds or recalibration against a bar of equal false-alarm rates with no loss in detection.
- **New hospitals.** eICU spans many hospitals. Hold out whole hospitals, train on the rest, and
  measure how much of the 0.68–0.70 drop each fix recovers.

## 3. Our own sequence model

Forge designs its own GRU instead of borrowing YAIB's. The architecture search runs on open data
(CinC 2019, the eICU demo) on Vir's Modal compute; only the final fits on credentialed eICU and
MIMIC-IV run on the AWS worker. The bar: beat the current blend paired on the same patients, and
add to it as a blend member.

## 4. Safety and monitoring, designed by Forge

- **The compliance gate as a harness.** Forge designs evaluation harnesses with the Z3 protocol
  verification gate in the loop, so a model that breaks a paging rule fails before it is scored.
- **Deployment monitoring.** Forge's production overseer, adapted to sepsis risk scores, watches
  a deployed detector for drift in its inputs, its calibration and its alert rate, and raises a
  problem before it reaches a patient.

## 5. Toward a pilot

1. **Partners.** A hospital research partner and its review board approval.
2. **Silent mode.** AegisOS runs on live data and scores every patient, but pages no one. Its
   alerts are compared afterwards with what happened, which measures alert burden and lead time
   in a real workflow at no risk to patients.
3. **Supervised alerts.** Only after silent mode meets its registered bars, alerts go to a small
   clinical team, with the escalation and safety rules already in the paging OS.
4. **Regulatory path.** Work out with the partner which clearance a clinical decision support
   tool like this needs before any wider use.

The [policy briefing](POLICY_BRIEFING.md) sets out how we ask government offices for help with
the partners and programs this step needs.

## Timeline

Estimates are measured from when this plan was written, on the current single AWS worker (2 CPU
cores, 7.6 GB of memory). They come from what the eICU sepsis benchmark actually took: about
37 worker hours for the Forge campaign, about 3 days for the 25-run final, 38 hours for the GRU
rerun and an hour for the paired bootstrap. A new benchmark therefore costs roughly 6 to 8 days
of worker time end to end. A larger worker, or several, shortens every compute step; the pilot
steps depend on partners, not compute.

| When | What | What it depends on |
|---|---|---|
| **Next 2 weeks** | Register the wave 2 list. Start the code for one prediction per stay (mortality). Register and test the age-gap fix on MIMIC-IV | Worker time only |
| **Weeks 2 to 6** | Code for the new task types (one prediction per stay, the hourly kidney injury label, regression). ICU mortality on eICU and MIMIC-IV. Repeat the race and before-treatment analyses on eICU, finish the age-gap fix and the eICU hospital holdout. First Forge-designed GRU search on Modal | Worker time; Vir's Modal budget for the GRU search |
| **Months 2 to 4** | The rest of wave 2: acute kidney injury, kidney function, length of stay and the two extra sepsis definitions, about 10 benchmarks at 6 to 8 days each. Forge's GRU fitted on eICU and MIMIC-IV, then tested as a blend member. Z3 harness and deployment monitor built and tested on replayed data | Worker time: about 10 weeks on one worker, a few weeks on a larger one or several |
| **Months 3 to 6** | Find a hospital research partner and get review board approval. Wave 3 (HiRID, AUMCdb) once access is granted | Partners and data access, not compute |
| **Months 6 to 12** | Silent-mode pilot: AegisOS scores live patients and pages no one, long enough to measure alert burden and lead time against registered bars | A signed partner and its approval |
| **After silent mode** | Supervised alerts to a small clinical team, and the regulatory path, only if silent mode meets its bars | Silent-mode results |

The compute steps are the ones we control, and they are the most likely to hold. The partner,
approval and data access steps are the ones most likely to slip, and the pilot can't start until
they're done.

## Rules that don't change

- Results are registered before test data is scored, test runs are scored once, and losses are
  published.
- Credentialed data and anything derived from it stay on the AWS worker; only aggregates leave
  it. Open and synthetic data can use other compute.
- Nothing is called external validation unless it was scored at a hospital the model never
  trained on.
