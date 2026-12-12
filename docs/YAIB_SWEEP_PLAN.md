# The YAIB sweep: every task and database YAIB publishes

YAIB (van de Water et al., ICLR 2024) publishes baselines for five tasks on four ICU
databases. Our pipeline already runs YAIB's cohorts, splits and metric for eICU sepsis
([results](YAIB_BENCHMARK.md)). This plan takes the same method to the other 21 cells:
12 on data already on the AWS worker (eICU 2.0, MIMIC-IV 3.1, YAIB's base cohorts for
both) and 10 that need HiRID and AUMCdb access.

This is a plan, not a preregistration. The registered list will go in `artifacts/yaib/`
before any of its test runs are scored.

## Targets

The bar is the best model in YAIB's Table 3 (AUROC × 100, higher is better) or Table 4
(mean absolute error, lower is better: mg/dL for kidney function, hours for length of
stay) and, for the two extra sepsis definitions, Table 6.

| Wave | Database · task | Bar (best published) | Where we stand |
| --- | --- | --- | --- |
| 1 | eICU · sepsis | AUROC 77.4 (GRU) | 80.8 over 25 runs; GRU rerun on the same patients 76.7; ours +4.1 [3.8, 4.4] paired, higher on 25 of 25 runs |
| 1 | MIMIC-IV · sepsis | AUROC 83.6 (GRU) | 86.0 over 25 runs (eICU recipe, untuned); GRU rerun on the same patients 83.6; ours +2.5 [2.1, 2.8] paired, higher on 25 of 25 runs |
| 2 | eICU · ICU mortality | AUROC 86.0 (GRU) | |
| 2 | MIMIC-IV · ICU mortality | AUROC 87.7 (LightGBM) | |
| 2 | eICU · acute kidney injury | AUROC 90.9 (GRU) | |
| 2 | MIMIC-IV · acute kidney injury | AUROC 90.7 (GRU) | |
| 2 | eICU · kidney function | MAE 0.28 (LSTM) | |
| 2 | MIMIC-IV · kidney function | MAE 0.24 (LightGBM) | |
| 2 | eICU · length of stay | MAE 38.2 h (Transformer) | |
| 2 | MIMIC-IV · length of stay | MAE 39.0 h (Transformer) | |
| 2 | MIMIC-IV · sepsis, Moor definition | AUROC 80.9 (GRU) | |
| 2 | MIMIC-IV · sepsis, Calvert definition | AUROC 89.2 (GRU) | |
| 3 | HiRID · ICU mortality | AUROC 84.9 (Transformer) | |
| 3 | HiRID · acute kidney injury | AUROC 82.2 (GRU) | |
| 3 | HiRID · sepsis | AUROC 80.8 (TCN, Transformer) | |
| 3 | HiRID · kidney function | MAE 0.23 (TCN) | |
| 3 | HiRID · length of stay | MAE 39.1 h (Transformer) | |
| 3 | AUMCdb · ICU mortality | AUROC 84.5 (LightGBM) | |
| 3 | AUMCdb · acute kidney injury | AUROC 90.6 (GRU) | |
| 3 | AUMCdb · sepsis | AUROC 80.7 (Transformer) | |
| 3 | AUMCdb · kidney function | MAE 0.24 (elastic net) | |
| 3 | AUMCdb · length of stay | MAE 41.8 h (Transformer) | |

The hardest bars are acute kidney injury on eICU and MIMIC-IV, where YAIB's GRU leads its
LightGBM by 6 to 7 points. That is the same feature gap our features closed for sepsis. The
easiest is MIMIC-IV mortality, where the best published model is a LightGBM.

## Waves

1. **Wave 1, no new code. Done.** Both sepsis benchmarks are beaten paired against YAIB's GRU:
   eICU +4.1 [3.8, 4.4], MIMIC-IV +2.5 [2.1, 2.8], each higher on 25 of 25 runs.
2. **Wave 2, same data, new tasks.** The pipeline knows only the hourly sepsis label. It
   needs one prediction per stay after 24 hours (mortality; `bench --target stay` is a
   start), an hourly label (acute kidney injury), and regression (kidney function, length
   of stay). Mortality first, as the cheapest. Gate: the list is registered.
3. **Wave 3, two European databases.** HiRID (PhysioNet, its own data use agreement) and
   AUMCdb (requested from Amsterdam UMC). These also test the model at hospitals in other
   countries. Gate: access granted.

## Each benchmark, the same way

1. Generate YAIB's cohort for the database and task with YAIB-cohorts
   (`yaib-cohorts:74ac699` on the worker).
2. Register the benchmark, its bar, its metric and the comparison.
3. Fit Alloy's recipe, then a Forge YAIB campaign on development runs 0:0 and 0:1 only.
4. Rerun YAIB's best baselines on the same cohort: LightGBM and logistic regression
   through `yaib_lean_baseline.py`, the GRU through `yaib_dl_baseline.py`.
5. Freeze the winner, score the 25 test runs once, and run the paired patient bootstrap
   against each rerun baseline.
6. Publish the result in [YAIB_BENCHMARK](YAIB_BENCHMARK.md), win or loss.

## Rules

- Every registered benchmark is reported, including the ones we lose.
- A benchmark counts as beaten only when ours wins the paired bootstrap against YAIB's best
  baseline rerun on the same patients, with the interval above zero. Beating the published
  number alone is reported as unpaired.
- Test runs are scored once, after the design is frozen.
- Credentialed data and anything derived from it stay on the AWS worker; only aggregate
  scores leave it. Open-data work (PhysioNet 2012, CinC 2019) can use non-credentialed
  compute.

## Open decisions

- A larger worker: on the 2-vCPU, 7.6 GB worker one 25-run result takes about 2 days, and
  each baseline rerun about as long.
- Data access applications for HiRID and AUMCdb.
