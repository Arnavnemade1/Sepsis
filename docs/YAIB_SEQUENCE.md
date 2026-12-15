# A sequence member under YAIB's protocol

`backend/ml/yaib/sequence.py` trains a causal sequence model (GRU, TCN or transformer) on a
YAIB cohort's hourly variables. It writes predictions that the tree members' blend can take in.
It is built to be weighed as a member of the blend (`yaib_ensemble`), not as a rival to it. On
CinC, a TCN alone lost to the tree stack ([SEQUENCE_PATIENT_NULL](SEQUENCE_PATIENT_NULL.md)). In
Forge's pretraining lane, a sequence model added to a tree on open data.

## What it shares with the trees

- **Splits and rows.**
  - It uses `bench.run`'s splits: the same repetitions, folds and seed.
  - It scores the same labelled hours, in the same order.
  - It writes `val_r*_f*.parquet` and `ours_r*_f*.parquet` with the same columns and types.
  - Before it writes, it checks its rows against `bench.run`'s rule and refuses any difference.
    So `yaib_ensemble.aligned` blends it with tree members without reordering anything.
- **Results.**
  - It writes `yaib_bench/1` results, with epochs as rounds.
  - Under `--validation-only` it computes no test metric.
- **Plans.**
  - A configuration with `"learner": "sequence"` runs it through `yaib_sweep.command`.
  - That means Forge's YAIB lane runner and `yaib_final` (single and ensemble selections) run a
    sequence member with no other change.
- **Checkpoints.**
  - `--resume-dir` keeps each finished run and each epoch's state.
  - A stopped run resumes to exactly where an unbroken run ends: each epoch's order and
    dropout come from (seed, run, epoch).
  - A directory belongs to one experiment, and anything else is refused.

## The model

- **Inputs.**
  - For each of the 48 variables, three inputs: its value standardised and carried forward,
    whether it was measured that hour, and hours since it was last measured (capped at 48).
  - For each of the 4 static variables, its value and whether it is missing.
  - The hour of the stay, on a log scale.
- **Standardisation.** Each run uses robust statistics from its own training stays only.
- **The model itself.**
  - A causal encoder, so the score at hour t has seen hours 0 to t only.
  - An hourly sepsis head on top, trained with a class-balanced loss.
  - Early stopping on validation AUROC.
- **Scoring.** Validation and test stays are scored whole.

`seqmodel.py` holds the encoders. It is a copy of Forge's pretraining lane model
(`services/sepsis/pretrain/model.py`), so a lane checkpoint (`--pretrained`) loads with every
parameter checked. Each lane checkpoint records the model's logits on a fixed input. A
checkpoint is used only if this copy reproduces them (within 1e-4). A checkpoint written by
Forge's torch 2.14 reproduces them here under torch 2.8 to 1e-6, for all three architectures.
Its architecture must match the plan, and its class must be open or credentialed.

## Memory and time

- **Memory.** The cohort's variables are held once, as float32. A planned peak over the host's
  free memory (its cgroup limit in a container) is refused before fitting.
- **Measured on the open eICU demo.**
  - Two runs of a small GRU take 18 s at 580 MB.
  - Training speed at 2 threads, in rows a second:
    - GRU 64×1: 345k;
    - transformer 64×2: 86k;
    - TCN 64×4: 49k.
- **Full eICU.** An epoch reads about 5.1M hours. The worker's speed against the Mac is
  measured by Forge's `trial probe` before a run is planned.

## Running it

```bash
python -m backend.ml.yaib.sequence run COHORT --runs 0:0,0:1 --validation-only \
  --resume-dir WORK/seq --save-validation WORK/validation/seq --out seq.json --arch gru --hidden 64
python -m backend.ml.scripts.verify_yaib_sequence   # 17 synthetic checks, about 2 s
```

The credentialed cohorts (eICU, MIMIC-IV) are fitted on the AWS worker only, through Forge's
YAIB lane, which first weighs the member against the blend on validation. On this machine, use
the open demo or synthetic cohorts.
