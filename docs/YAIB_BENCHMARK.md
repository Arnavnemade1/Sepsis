# Our model under YAIB's protocol

[YAIB](https://github.com/rvandewater/YAIB) ("Yet Another ICU Benchmark", van de Water et
al., ICLR 2024) defines an hourly sepsis task on MIMIC-IV, eICU, HiRID and AmsterdamUMCdb.
All four datasets share one cohort format, and the benchmark publishes baselines. YAIB's
own finding is that the cohort and preprocessing move results more than the choice of
model does. A number is therefore comparable only if it was made on YAIB's cohort, YAIB's
splits and YAIB's metric. `backend/ml/yaib/` makes that true for our model.

## Where the full eICU run stands (2026-11-22)

The final 25-run result is **0.8031774 mean AUROC** and **0.0661157 mean AUPRC** on
the regenerated YAIB eICU sepsis cohort (123,412 stays, 5,639 septic, 6,416,789
labelled hours). The aggregate is on the credentialed worker at
`/srv/aegis/yaib-final-fd9dd6f/final.json`; the 25 private prediction files stay in
the lake. [This beta graphic](figures/yaib-eicu-sepsis-beta.png) places the score beside
all six eICU sepsis baselines in YAIB's ICLR 2024 Table 3. It is an **unpaired
orientation**, because the original paper's cohort was generated at a different time.

Before the final run, development evidence on two of the 25 runs (repetition 0, folds
0 and 1) at the default learner settings was:

| Feature set | Columns | Validation AUROC (fold 0, fold 1) | Mean |
|---|---|---|---|
| `base` | 443 | 0.7727, 0.7903 | 0.7815 |
| `rich` | 695 | 0.7807, 0.7897 | **0.7852** |

`rich` was chosen by the rule fixed below (validation only). The two development
results also carry those two runs' test AUROC, and they were read: 0.785 and 0.786 for
`rich`, 0.783 and 0.780 for `base`. They chose nothing and are not substituted for the
25-run result. YAIB's best published eICU baseline in Table 3 is the GRU at 0.774.

The learner's settings were then chosen by the registered sweep
([plan](../artifacts/yaib/eicu_sweep_prereg.json),
[result](../artifacts/yaib/eicu_sweep_selection.json); validation AUROC only, 3.1 hours):

| Configuration | Fold 0 | Fold 1 | Mean | Rounds |
|---|---|---|---|---|
| default (reference) | 0.7807 | 0.7897 | 0.7852 | 188, 245 |
| unbalanced | 0.7917 | not run (stage 1 only) | | 344 |
| slow | 0.7929 | not run (stage 1 only) | | 397 |
| slow_unbalanced | 0.8006 | 0.8106 | 0.8056 | 1,100, 762 |
| **deep_unbalanced** | 0.8009 | 0.8111 | **0.8060** | 296, 309 |

`deep_unbalanced` is chosen: 127 leaves, learning rate 0.03, at least 400 rows per leaf,
column sample 0.3, row sample 0.7, L2 10, no class weighting. Its lead over the default is
0.0208, twenty times the registered margin. Its lead over `slow_unbalanced` is 0.0004,
which two folds cannot separate; the rule takes the higher mean, and it is also the
cheaper of the two (about 300 rounds against about 900). Dropping the class weighting and
regularising harder each helped on their own (fold 0: +0.011 and +0.012), and together
they gave +0.020. No test metric of any candidate was computed.

The paired comparisons finished on 2026-11-22 (below), after two failures. YAIB's own LightGBM baseline first failed its
one-fold resource probe (exit 137, zero predictions) near the 7 GiB container memory
limit with heavy swap use. A second one-fold probe with an extra 8 GiB of swap failed
the same way on 2026-11-13: exit 137 after 3,528 s, zero predictions, 7,168 MB peak
container memory and 31,080 MB peak host swap. The follow-up service refused to start the
25-run baseline, as designed, so there was no paired result then. YAIB's LightGBM baseline does
not fit on this 7.6 GB worker as shipped, and the AWS Free plan blocked changing the worker
to a 64 GiB instance.

Both probes finished preprocessing (about 25 minutes) and were killed while YAIB built the
train dataset. That step holds copies only YAIB's deep-learning models read: the padded
item cache (`train_common.ram_cache = True` in `BinaryClassification.gin`), a per-stay
float32 copy of every split, and three copies of the features on their way to the float32
array the model is given. `backend/ml/scripts/yaib_lean_baseline.py` runs the same YAIB
code, data, splits and published hyperparameters without those copies. It binds
`ram_cache=False` through YAIB's own `-hp`, uses a dataset subclass that builds a stay's
arrays only when asked, and casts the features to float32 once, after preprocessing.
YAIB's checkout is not modified.

That the model sees the same inputs is checked, not assumed.
`deploy/physionet/yaib_lean_check.sh` runs stock YAIB and the lean driver on YAIB's open
eICU demo cohort. On 2026-11-19 (revision bc41a78) it passed for LightGBM and for logistic
regression: in all 5 runs of each, the label and probability columns were byte-identical
row by row and the (stay, hour) id sets were identical. The id columns' *order* is not
compared. YAIB writes them from its unsorted frame, and two stock runs reproduced their own
files byte for byte in 0 of 5 runs. `bench compare` pairs rows by sorted position for that
reason.

The first 25-run attempts (2026-11-19) scored fold 0 for each model and were killed
starting fold 1 with swap full: YAIB's `execute_repeated_cv` still holds the previous
fold's data while it preprocesses the next. The driver now empties that data first
(revision a76fe61; the folds stay in one process, so each starts from stock YAIB's random
state). The gate passed again on that revision, 5 of 5 runs identical for each model. The
rerun started 2026-11-19 23:40 UTC and was past fold 1 at 01:27 UTC (19.2 GB peak swap,
about 53 minutes a fold). It runs LightGBM's 25 runs and their paired patient bootstrap,
then the same for logistic regression (`deploy/physionet/yaib_lean_followup.sh`).

**LightGBM, paired (2026-11-21).** All 25 runs finished (2026-11-20 23:13 UTC, 19.8 GB peak
swap). YAIB's own LightGBM scored a mean test AUROC of 0.761 (range 0.745 to 0.771; AUPRC
0.049), against our 0.803 (AUPRC 0.066). Its published figure is 0.691. The run here used the
lean driver on our regenerated cohort. Stock YAIB has never completed on the full cohort on
this worker, and the driver was checked identical to it on the demo only, so this does not
show what stock YAIB would score, or why the two figures differ. The paired patient bootstrap (1,000
resamples, same test rows, 25 runs) gives our model **+0.042 AUROC, 95% CI 0.040 to 0.045**.
The interval excludes zero, so on this protocol our model is better than YAIB's LightGBM.

**Logistic regression, paired (2026-11-22).** All 25 runs finished (2026-11-22 09:06 UTC,
18.0 GB peak swap). With the same lean driver it scored a mean test AUROC of 0.712 (range
0.693 to 0.721; AUPRC 0.028), against our 0.803 (AUPRC 0.066). Its published figure is
0.718. The same paired bootstrap gives our model **+0.091 AUROC, 95% CI 0.087 to 0.096**.

| YAIB baseline (lean driver) | Its AUROC | Its AUPRC | Ours minus it, AUROC (95% CI) | Runs where ours is higher (AUROC) | Smallest gap in a run |
|---|---|---|---|---|---|
| LightGBM | 0.7609 | 0.0490 | +0.042 (0.040 to 0.045) | 25 of 25 | +0.036 |
| Logistic regression | 0.7120 | 0.0283 | +0.091 (0.087 to 0.096) | 25 of 25 | +0.086 |

The GRU, YAIB's best published eICU model (0.774), has now run all 25 runs on the same
patients and splits (below). The other deep models (LSTM, TCN, Transformer) have not been run.

**GRU.** YAIB af9a5b3 saves per-hour test predictions only for its ML models, so
`backend/ml/scripts/yaib_dl_baseline.py` records YAIB's own test pass and writes
`pred_indicators.csv`. Its test loader drops the last partial batch of stays, so the driver
scores those with the same tested model, and the file covers every labelled test hour. Full eICU
does not fit the 7.6 GB worker with YAIB's padded item cache (the first probe swapped for an hour
without a training step), so the run binds `train_common.ram_cache=False`, YAIB's own setting.
`deploy/physionet/yaib_gru_check.sh` gates both on the eICU demo: in all 5 runs the test AUC with
the cache off equals stock YAIB's with it on, and the AUROC recomputed from the saved rows YAIB
scored equals YAIB's logged test AUC (differences under 1e-7). A demo run with a small batch also
exercised the dropped-stay path (52 of 180 stays scored by the driver).

All 25 runs finished with no errors (`deploy/physionet/yaib_gru_run.sh`, MODE=full; 38 worker
hours, about 1.5 hours a run, 7 GB plus at most 9.9 GB swap). YAIB's GRU, rerun on our
regenerated cohort, scored a mean test AUROC of **0.767** (range 0.752 to 0.781), close to its
published 0.774. Unlike LightGBM (0.761 rerun against 0.691 published), it did not gain from the
rerun.

| Run by run, 25 runs | Mean test AUROC | Minus the GRU's | Runs above the GRU | Smallest gap in a run |
|---|---|---|---|---|
| YAIB's GRU (rerun) | 0.767 | | | |
| Alloy | 0.803 | +0.036 | | |
| yaib-eicu-2 blend | 0.808 | +0.041 | 25 of 25 | +0.031 |

The blend's AUROC is higher than the GRU's on every one of the 25 runs, including all five runs
of repetition 3, where every model scores lowest (blend 0.794 to 0.798, GRU 0.752 to 0.756). The
paired patient bootstrap (1,000 resamples, the same statistic as the LightGBM and logistic
regression comparisons) gives the blend **+0.041 AUROC, 95% CI 0.038 to 0.044** over YAIB's GRU.
The interval excludes zero, so on this protocol the blend is better than YAIB's GRU, its best
published eICU model. Alloy alone, by the same bootstrap, beats YAIB's GRU by **+0.036 AUROC, 95% CI 0.033 to 0.039**.

During that run, `deploy/physionet/yaib_compress_preds.sh` gzips LightGBM's prediction files
once its paired aggregate exists, to make disk room for logistic regression. Re-running the
LightGBM comparison needs them unzipped first. `deploy/physionet/yaib_guardian.sh` (a 5-minute
systemd timer on the worker, needing no laptop login) records status and alerts in
`/srv/aegis/guardian/`. Its only automatic actions are journal, package-cache and build-cache
cleanup, and the same LightGBM compression.

That bootstrap took 2 h 41 min on the worker, single-threaded and silent: sklearn's weighted
AUROC re-sorts about 1.28M rows 50,000 times. `backend/ml/scripts/yaib_paired_fast.py`
computes the same statistic: the same `_join` pairing, the same random stream, and the same
ties-count-half weighted AUROC. It sorts each run once, so a draw needs only a gather and
grouped sums (15 ms against sklearn's 125 ms at eICU scale, the same value to 0.0). It
prints per-repetition progress and reads `pred_indicators.csv.gz`.
`verify_yaib_paired_fast` (in `make verify-yaib`) checks it against `bench.compare` to
1e-12, with and without ties, and on draws that skip single-class runs. It also checks
that a tie-blind variant is caught. It lives in `scripts/` because editing
`backend/ml/yaib/*.py` changes every fit identity. The logistic regression chain
(a76fe61) was already running and used `bench compare`. Later chains default to the fast one
(`COMPARE`, `COMPARE_SRC` in `yaib_lean_followup.sh`), compress each model's predictions
after its paired aggregate, and refuse to start a model with less than `MIN_FREE_MB` (5,000)
free. `deploy/physionet/box_run.sh` runs a script on the worker over SSM. It exits 3 on an
expired `aws login` instead of polling forever.

These paired results are comparisons with YAIB's baselines, not a world ranking against all
published models.

The eICU demo numbers further down only show that the pipeline works.

## MIMIC-IV: Alloy's eICU recipe, unchanged

Alloy's frozen eICU configuration (`rich` features, `deep_unbalanced`) ran all 25 runs on YAIB's
regenerated MIMIC-IV sepsis cohort with nothing tuned on MIMIC-IV, followed by YAIB's GRU and
LightGBM at their published MIMIC-IV settings (`miiv_models.sh` on the worker; 12,685 test stays
and 678,999 test hours a run). The GRU ran through an earlier capture driver with the same design
as `yaib_dl_baseline.py`: it leaves YAIB's training and test alone and then scores every test stay
with the tested model. Its demo gate passed (5 of 5 runs identical to stock YAIB), and in all 25
runs its saved rows are the same test hours as ours.

| Run by run, 25 runs | Mean test AUROC | Published | Ours minus it, AUROC (95% CI) | Runs where ours is higher | Smallest gap in a run |
|---|---|---|---|---|---|
| Alloy (eICU recipe) | **0.860** | | | | |
| YAIB's GRU (rerun) | 0.836 (range 0.813 to 0.848) | 0.836 | **+0.025 (0.021 to 0.028)** | 25 of 25 | +0.013 |
| YAIB's LightGBM (rerun) | | 0.775 | **+0.028 (0.025 to 0.030)** | | |

YAIB's GRU, its best published MIMIC-IV model, reproduced its published 0.836 exactly on our
cohort, and Alloy's recipe beats it on every run with an interval well above zero. Logistic
regression was stopped after about 10 hours with no run finished (its solver thrashed in swap on
the 7.6 GB worker), so it is compared only with its published 0.771, unpaired. The yaib-eicu-2
blend has not been run on MIMIC-IV.

## What is YAIB's, and what is ours

| Piece | Source |
|---|---|
| Cohort (`dyn` / `sta` / `outc` parquet) | YAIB's cohort generation. It is read as is: nothing is added, dropped or relabelled. |
| Splits | YAIB's `make_single_split_polars`, reproduced in `splits.py` |
| Metric | YAIB's: AUROC and AUPRC over every labelled test hour, per run; then the mean, the field YAIB labels "std", and a t interval over the 25 runs |
| Baselines | YAIB's code and published hyperparameters. `run_baseline.py` only turns on saving per-hour predictions. The full eICU runs needed `yaib_lean_baseline.py`, which also changes memory handling and was checked identical to stock on the demo only. |
| Features and learner | Ours: causal hourly features from the same 48 dynamic and 4 static variables, then LightGBM |

## Evidence that the protocol is YAIB's

| Check | Result |
|---|---|
| Our split vs YAIB's own function, every (repetition, fold) | 25/25 identical on the eICU demo and on the synthetic cohort (YAIB af9a5b3, seed 1234) |
| Under YAIB's scikit-learn 1.5.2 and our 1.6.1 | Identical split fingerprints |
| YAIB's logged mean AUROC, recomputed from its saved predictions | 0.6495 = 0.6495 |
| Saving predictions changes YAIB's result | No (0.6495 with and without) |

`verify_yaib` pins three of those fingerprints, so CI checks the split against YAIB without
YAIB installed. When YAIB is installed, it also runs the live 25-run conformance check.

## Two things to know about YAIB's output

1. **Its "std" is a standard error.** `aggregate_results` reports the population SD over
   runs divided by √n. We report the same field under the name `*_yaib_std_field`, keep
   the plain SD as `*_sd_over_runs`, and add YAIB's t interval.
2. **Its saved row ids are out of order.** In `pred_indicators.csv`, the labels and
   predictions are in (stay, hour) order, but the stay/hour ids written beside them are
   not. The polars loader takes the ids before it sorts the features. YAIB's own metric is
   unaffected, because the labels and predictions stay aligned. But anyone who joins on
   the written ids pairs 324 of 7,970 eICU-demo rows with another hour's label.
   `bench.compare` therefore pairs rows by sorted position. It accepts that pairing only
   when the two id sets are identical and every label agrees position by position, and it
   refuses anything else.

## The eICU demo (pipeline check, not a claim)

896 stays, 63 of them septic, seed 1234, 5 × 5 runs:

| Model | AUROC mean | YAIB "std" |
|---|---|---|
| YAIB LightGBM (YAIB's own run) | 0.649 | 0.021 |
| Ours (LightGBM, our features) | 0.661 | 0.015 |
| Paired, ours − YAIB, bootstrap over test stays | +0.011 [−0.028, +0.050] | |

The interval includes zero, so there is no difference to report. That is expected with 63
septic stays.

The paired test was also calibrated on null data. On 200 synthetic seeds where neither
model carries signal, its 95% interval excluded zero 7% of the time, close to the nominal
5%.

## The bar, fixed before any credentialed run

For each dataset, we call our model better than a YAIB baseline only if the paired AUROC
difference (bootstrap over test stays, every run) has a 95% interval entirely above zero.
The baseline is YAIB's own run of that model, with YAIB's tuning.

"Best" means better than every YAIB baseline we ran on that dataset. A tie or a loss is
reported as it comes out.

### The published numbers to beat

YAIB's paper (ICLR 2024, sepsis, AUROC × 100, mean ± its "std" field):

| Model | eICU | MIMIC-IV |
|---|---|---|
| LR | 71.8 ± 0.3 | 77.1 ± 0.4 |
| LightGBM | 69.1 ± 0.3 | 77.5 ± 0.3 |
| GRU | **77.4 ± 0.2** | **83.6 ± 0.3** |
| LSTM | 74.0 ± 0.2 | 82.0 ± 0.3 |
| TCN | 76.7 ± 0.1 | 82.7 ± 0.3 |
| Transformer | 76.2 ± 0.1 | 80.0 ± 0.8 |

The recurrent and convolutional models beat the tree models by 5-8 points. YAIB's tree
models see only the history's min, max, mean and count of each variable, so that gap
measures features rather than learners. Our learner is also a tree model, so this is the
gap our features have to close.

A comparison with this table is unpaired, and it rests on a cohort regenerated with
today's ricu. We regenerated YAIB's eICU demo with ricu at YAIB-cohorts' pinned commit and
got 873 of YAIB's 896 shipped stays, with 62 of 63 septic stays. The README of
YAIB-cohorts warns of this ("might differ marginally"). The paired claims use YAIB's own
code on our regenerated cohort, so both sides see the same rows.

### Model selection

The `rich` feature set (`--feature-set rich`) adds 6-hour extremes, 1- and 24-hour
changes, change from the stay's first value, and a SOFA proxy with its 24-hour change
and its rise above the stay's best value. Sepsis-3 is an acute SOFA rise, and no YAIB
model is handed one. Whether `rich` replaces `base`, and any learner setting, is chosen
on the validation AUROC of repetition 0's first folds, which every run now reports. The
test folds are scored once, with the chosen configuration.

The learner's settings are chosen the same way, by a sweep registered before it ran
(`artifacts/yaib/eicu_sweep_prereg.json`, `backend/ml/scripts/yaib_sweep.py`):

- Stage 1 fits every candidate on run 0:0. Stage 2 fits the best two on run 0:1 as well.
- The choice is the highest mean validation AUROC over both runs. The default keeps its
  place unless a candidate leads it by more than 0.001: four candidates on two folds
  cannot separate less.
- Every candidate runs with `--validation-only`, which leaves the test metric out of the
  result file. The sweep refuses to read a result that carries one.
- `backend/ml/scripts/yaib_final.py` then runs all 25 with whatever `selection.json`
  names. It recomputes the rule on the recorded validation scores and refuses a
  selection that does not follow from them. It uses the sweep's checkpoint directory, so
  the two development fits are resumed, not repeated.

The candidates: no class weighting; the slower, more regularised settings GENESIS tuned
on CinC 2019 (learning rate 0.02, 800 rows per leaf, column sample 0.3, L2 10); both
together; and larger trees (127 leaves) under the same regularisation.

### A second sweep: trend features (v2)

Registered in `artifacts/yaib/eicu_v2_prereg.json` before any MIMIC-IV result existed,
with the same rule. The reference is Alloy itself (`rich`, `deep_unbalanced`), at its
recorded validation scores and not re-fitted. A candidate replaces it only by leading
its mean validation AUROC on runs 0:0 and 0:1 by more than 0.001.

The `trend` set adds, to every `rich` column:

- the SD of the measured values over 6 and 24 hours;
- their least-squares slope over 12 hours.

These are added for the ten variables charted often enough to have a spread within hours:
the vitals, urine output, glucose and lactate. The same three columns for all 48
variables (839 columns) do not fit the 7.6 GB worker by the memory plan; the ten do
(725 columns, 5.9 GB peak).

The candidates are Alloy's learner on `trend` and three changes to it:

- half the learning rate with twice the leaves;
- `extra_trees`;
- `path_smooth` 10.

Averaging several seeds was left out: it multiplies the 25-run protocol's cost by the
number of seeds on a two-vCPU machine.

- **If a candidate wins,** it runs the 25 eICU runs. It is then compared with Alloy (paired,
  same runs and splits) and with YAIB's GRU, and runs on MIMIC-IV unchanged.
- **If Alloy keeps its place,** `yaib_final` refuses to run anything: there is no new
  configuration.

The MIMIC-IV run of Alloy's frozen eICU recipe is not affected either way.

### Baselines without re-tuning

YAIB tunes each model once, on its first folds, then fixes the result for all 25 runs. On
the 2-vCPU worker that search does not fit: logistic-regression tuning alone took 3 hours
on the 896-stay demo. So the baselines run YAIB's own code with the values of YAIB's own
published eICU models (YAIB-models, repetition 0 fold 0), fixed in
`backend/ml/yaib/gin/*_eicu_published.gin`:

| Model | Fixed values |
|---|---|
| LightGBM | 52 leaves, depth 7, min 1,000 rows per leaf, column sample 0.897, row sample 0.604 |
| LR | elastic net (l1 ratio 0.620), C 0.00198, saga, 100 iterations as published |
| GRU | 2 layers, hidden size 77, Adam lr 8.51e-5, weight decay 1e-6 |

The values were read without executing the published files: the pickle was
disassembled, and the torch file was loaded with `weights_only=True`.

## Running it on the AWS box

This step needs the credentialed MIMIC-IV and eICU data, the eICU data-use agreement, and
YAIB's cohort generation, which runs in R (ricu).

```
# 1. YAIB at the pinned commit, in its own environment
git clone https://github.com/rvandewater/YAIB && git -C YAIB checkout af9a5b3
pip install -e YAIB

# 2. YAIB's baselines, with per-hour predictions (run from inside the YAIB checkout)
python -m backend.ml.yaib.run_baseline train -d <cohort> -n miiv -t BinaryClassification \
    -tn Sepsis -m LGBMClassifier --seed 1234 --tune -l <logs>

# 3. ours, on the same cohort and seed (predictions stay in the lake)
python -m backend.ml.yaib.bench run <cohort> --seed 1234 --out ours.json --predictions <lake>/ours

# 4. the paired comparison (aggregates only)
python -m backend.ml.yaib.bench compare --ours <lake>/ours --yaib <logs>/miiv/Sepsis/LGBMClassifier \
    --out compare.json
```

Memory: the feature matrix is 443 float32 columns, about 1.8 kB per stay-hour, and a fit
also holds the training rows' copy and LightGBM's binned data. Price a cohort before
running, and keep the matrix on disk on the 7.6 GB worker:

```
python -m backend.ml.yaib.bench plan <cohort> --features     # planned peak vs MemAvailable
python -m backend.ml.yaib.bench run <cohort> ... --features <lake>/X.npy
```

`run` refuses up front when the planned peak exceeds 85% of available memory. One heavy
job at a time.

Compute: YAIB's LR and LightGBM baselines run on the CPU worker. Its neural baselines
(GRU, LSTM, TCN, Transformer) with `--tune` were trained on GPUs. Their cost on the
2-vCPU worker is unmeasured: time them on the open demo first and scale by row count.
If a tuned 25-run protocol does not fit the time available, compare paired with LR and
LightGBM, and cite YAIB's published neural-model numbers as published (not paired, and
labelled so).


## Resumable private experiments

Use `--resume-dir` instead of `--features` when a benchmark must survive worker stops:

```sh
python -m backend.ml.yaib.bench run /lake/yaib-cohorts/sepsis/eicu \
  --seed 1234 --feature-set base \
  --resume-dir /lake/yaib-work/checkpoints/base-fixed \
  --predictions /lake/yaib-work/ours --out /output/ours.json
```

Rerun the same command after interruption. The first call creates a private experiment
manifest, a validated row-major feature matrix, and one checkpoint after each completed
fit. Committed fits are loaded without training again; any missing prediction export is
regenerated from that fit's saved probabilities. Only the unfinished fit is repeated.
A feature build interrupted before its commit receipt is rebuilt, rather than trusted.
There is no resume within a single booster fit or unfinished matrix build.

The manifest fixes the content hashes of dynamic/static rows and labels, the feature
set, training configuration, cross-validation counts and seed, all YAIB module sources,
and the numeric-library versions. Changing these inputs refuses reuse and requires a
new directory. The requested run subset may grow (for example, from two development
folds to the full protocol) only with those fixed settings and original splits. Select
the feature set on validation AUROC only. Reuse does not authorize test-set selection.

Receipts, matrix data and per-run probabilities commit through atomic replacement and
file/directory synchronization. Checksums reject torn or changed files. A nonblocking
file lock prevents two coordinators from writing the same experiment. Before building,
free disk must cover both the column-major scratch and row-major matrix, plus receipt
headroom. Partial owned feature files are removed on a failed build. The independent
`aegis-heavy` lock still governs shared-host compute; checkpoint locking does not grant
a host reservation or defeat the six-hour cap of other experiment lanes.

Keep the entire resume directory and prediction exports inside the credentialed lake.
New resume directories are mode 0700; an existing directory that permits group or
other access is refused, without changing its permissions.
The JSON manifest contains hashes, not patient rows; its binary matrix and probability
files are nevertheless private derivatives. No patient artifact is sent to a hosted
model or committed to GitHub. For API calls, reload the cohort before each `run`: the
existing streamed path drops dynamic columns after building to release memory.

Verification uses invented patients only:

```sh
python -m backend.ml.scripts.verify_yaib
python -m backend.ml.scripts.verify_yaib_resume
```

The resume checks include interruption/replay, zero-fit completed recovery, feature
and probability corruption, edited validation receipts, changed input/configuration/
source/environment, concurrent writers, disk exhaustion before work, and parity of
real streamed LightGBM predictions and metrics. This infrastructure preserves training
semantics; it does not establish a clinical AUROC improvement.


## One matrix for every configuration

A learner setting does not change a feature. The experiment checkpoint above is keyed by
the whole experiment, so each configuration used to rebuild the cohort's matrix: 18 GB
and ten minutes on full eICU, on a disk with 16 GB free. `--feature-store <dir>` (with
`--resume-dir`) keeps the matrix in a store keyed only by what decides it: the cohort's
content hashes, the feature set, `features.py` and `cohort.py`, and the environment. Every
configuration with that identity shares one file, validated by content hash on each open.

```sh
# share a matrix an experiment already committed: checked, then hard-linked (no copy)
python -m backend.ml.yaib.bench adopt-features <cohort> --feature-set rich \
    --from <old checkpoint dir> --feature-store <lake>/feature-store
```

Adoption is refused unless the old experiment's receipt is intact, its matrix still
hashes to that receipt, and its feature identity is the store's. On the worker the 695-
column matrix built for the development run was adopted in two minutes at no disk cost.

The invented-patient checks (`verify_yaib_resume`, 28 in all) cover: two configurations
build once (and twice without the store); a second feature set gets its own matrix; a
flipped byte in the store is refused; adoption shares the inode and refuses another
feature set, a changed matrix and an edited receipt; a whole sweep in real subprocesses
builds one matrix, writes no test metric, and its final call fits 23 of 25 runs.

## On the worker: sweep, then Forge, then the 25 runs

`deploy/physionet/yaib_conductor.sh` runs as its own unit and holds no lock. When the
sweep's unit exits with a `selection.json`, it writes the release marker the Forge
optimization worker waits for, starts no container until that worker has taken the box,
waits for its job (capped at six hours), and then starts the 25 runs, which queue behind
the heavy lock. The Forge worker's queue deadline would otherwise pass before the
benchmark's baselines finish. If the sweep fails, nothing is released and nothing starts.

## Forge campaign yaib-eicu-2: a frozen blend, scored once

Forge's YAIB lane ran an agent-driven search on the development runs 0:0 and 0:1 only.
Its gate chose a blend, and the blend was frozen
([selection](../artifacts/yaib/forge_yaib_eicu_2_selection.json)) before any of its test
runs were scored. It weighs three LightGBM members, each trained on the `rich` features
read from the trend matrix:

| Member | Weight | What it is |
| --- | --- | --- |
| `alloy_seedbag3_diagnostic` | 5/9 | Alloy's settings, three boosters at different seeds, averaged |
| `ewm_regularized_capacity` | 2/9 | adds the `ewm` family; 191 leaves, at least 600 rows per leaf, L2 20, feature fraction 0.4 |
| `ewm_ratios_fraction40` | 2/9 | adds the `ewm` and `ratios` families; Alloy's settings with feature fraction 0.4 |

On validation, cross-fitted between the two runs, it scored AUROC 0.8055 and 0.8153.
That is a lead of +0.0047 over the mean of Alloy's three seed refits, against a bar of
0.0037 that grew with the 44 candidates tried. Seed-bagged Alloy alone leads by
+0.0038, so most of the gain is averaging. These scores come from repeated selection on
the same two runs, so they are optimistic. The 25 runs decide.

`yaib_final` scores each member's 25 runs with the same code as Alloy's, resuming their
development fits, and combines the test predictions with the frozen weights. The result is
compared with Alloy's 25 runs, paired by run.

### The 25 runs

All three members finished with no errors. The blend's test result over the 25 runs is
**0.8078 mean AUROC** and **0.0684 mean AUPRC**, against Alloy's 0.8032 and 0.0661 on the
same runs and splits. The aggregate is on the worker at
`/srv/aegis/forge-yaib/yaib-eicu-2/final/final.json`; the predictions stay in the lake.

| Model | Test AUROC | Test AUPRC | AUROC minus Alloy's, paired by run | Runs above Alloy |
| --- | --- | --- | --- | --- |
| Alloy (`rich`, `deep_unbalanced`) | 0.8032 | 0.0661 | | |
| `alloy_seedbag3_diagnostic` alone | 0.8067 | 0.0680 | +0.0036 | 25 of 25 |
| `ewm_ratios_fraction40` alone | 0.8029 | 0.0661 | -0.0003 | 9 of 25 |
| `ewm_regularized_capacity` alone | 0.8034 | 0.0651 | +0.0002 | 14 of 25 |
| **The blend** | **0.8078** | **0.0684** | **+0.0046** | **25 of 25** |

Paired by run, the blend's AUROC gain is +0.0046 (smallest +0.0033, largest +0.0068;
t interval over the 25 differences 0.0042 to 0.0050). Its AUPRC gain is +0.0023
(smallest +0.0005, 25 of 25 runs; interval 0.0020 to 0.0027). The gain holds in every
repetition, from +0.0038 to +0.0056 AUROC. The 25 runs share patients across folds and
repetitions, so the t interval treats them as more independent than they are; the
25-of-25 count and the smallest per-run gain are the plainer evidence.

The test result matches validation: +0.0046 here against a +0.0047 validation lead.
Seed bagging gives most of it (+0.0036). The two `ewm` members are no better than Alloy
on their own, but blending them in adds about +0.0010 more. A stay-level paired bootstrap,
as used for the YAIB baselines, and the long-stay subgroup have not been run for the
blend yet.

## Genuine bounded LightGBM input

A Python row adapter with `__getitem__` is not automatically a `lightgbm.Sequence`.
LightGBM can instead convert it to SciPy CSR, materializing the full training matrix.
That hidden fallback explains the observed full-eICU container OOM after the fast
feature build. Small numerical parity tests alone did not catch the allocation.

The streamed path now instantiates a real Sequence lazily, rejects whole-array
conversion, samples scalar rows as float64 for the native bin constructor, and pushes
float32 batches of at most 8,192 rows. Prediction uses the same bounded batch size.
The feature-layout conversion keeps its separate large sequential disk blocks.

LightGBM's Sequence sample constructor reads `Dataset.get_params()`, whose default
filter omits settings such as `min_child_samples` and `num_threads`. The streamed
Dataset preserves the full originally supplied parameters for this native path,
matching dense construction. No split, label, class balance, boosting setting or
feature value is changed. After native bin creation, consumed sample buffers are
released before rows are pushed. Native datasets are explicitly released after
prediction. This adapter targets the pinned LightGBM 4.6 API; keep the dispatch,
buffer-lifetime and numerical parity checks when upgrading it.

Histogram construction is now explicitly column-wise (`force_col_wise=True`,
recorded in the model configuration), rather than allowing an automatic row-wise
trial to duplicate the dataset. This follows [LightGBM's memory guidance](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#force_col_wise).
Invented-data checks compare the old automatic mode with the bounded column-wise
path and require exactly equal probabilities, best rounds and validation AUROC.
Full-cohort clinical performance remains unmeasured until the scored runs complete.

The memory plan includes double sampled-column values, sample indices, retained
forward fills, gradients and histogram overhead. It distinguishes the already loaded
cohort from additional heap and independently checks the absolute peak against a
cgroup memory cap. The estimate remains a conservative plan, not a measured peak.

The cohort loader projects only required parquet columns, reads without parallel
column decoding, and converts with Arrow's `split_blocks=True, self_destruct=True`
to avoid a second consolidated numeric frame. The consumed Arrow table is never
accessed again. It normalizes owned frames without chained full-frame copies.
Stable stay/hour ordering, column dtypes,
labels and feature inputs remain unchanged. The resource probe records loading
separately from fitting so a loader allocation cannot be mistaken for native model
memory use. These conversion options follow [Arrow's memory guidance](https://arrow.apache.org/docs/python/pandas.html#reducing-memory-use-in-table-to-pandas).

```sh
python -m backend.ml.scripts.verify_yaib_streaming
```

These checks prove actual Sequence dispatch, prohibit CSR fallback and oversized
reads, verify exact predictions/rounds/validation scores (also above the default
200,000-row native sampling ceiling), and check cgroup budgeting and cleanup after
errors. The original protocol and resume checks remain required. Existing source-
hashed checkpoint directories require a new identity after this implementation change.
The contract is documented in the [LightGBM Sequence API](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Sequence.html).


A private full-cohort memory diagnostic can reuse an existing base matrix without
claiming its output as a benchmark or adopting it into a content-hashed cache:

```sh
python -m backend.ml.scripts.profile_yaib_fit \
  --cohort /cohorts/sepsis/eicu --features /work/X-base.npy \
  --output /work/native-probe/resources.json
```

This runs exactly one boosting round on the original first subject split. It records
fixed stage names, elapsed seconds and peak resident bytes; no score, prediction or
patient row is emitted. Native output stays in a private mode-0700 directory beside
the matrix. Run under `aegis-heavy` and the existing container memory cap, with a hard
execution timeout. A completed resource probe is not clinical performance evidence.
