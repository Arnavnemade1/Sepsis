# Policy briefing: what we tell government offices, and what we ask of them

AegisOS is now being presented to members of Congress and their health staff. This file is the
source for those conversations. Every number below links to the report that backs it, so any
staff member, reviewer or clinician can check it in this repository. Briefs and talking points
are written from this file; a claim that isn't here isn't made.

Meetings are with staff who have already seen the demo, so the conversation is about evidence,
what isn't done yet, and how the office can help, not about the product.

## The problem we describe

Sepsis is a leading cause of preventable hospital deaths, and outcomes worsen with every hour
treatment waits. The widely deployed Epic Sepsis Model scored 0.63 AUROC in independent external
validation while alerting on 18% of all hospitalizations (Wong et al., *JAMA Internal Medicine*,
2021). Weak discrimination plus a high alert volume trains clinicians to ignore alerts. AegisOS
is designed against that failure: two detectors can page, nothing else can lower or suppress a
page, and pages escalate until a clinician responds.

## The evidence we present

| Claim | Number | What it is | Source |
|---|---|---|---|
| Public ICU benchmark (YAIB, ICLR 2024), eICU sepsis | **0.808 AUROC** over 25 test runs, 123,412 ICU stays | Above every model the benchmark's authors published; their best, the GRU, is 0.774 | [YAIB_BENCHMARK](YAIB_BENCHMARK.md) |
| Same patients, against the benchmark's GRU | **+0.041 AUROC** [0.038, 0.044], higher on 25 of 25 runs | We reran the authors' own model on our exact patients and splits; it scored 0.767 | [YAIB_BENCHMARK](YAIB_BENCHMARK.md) |
| Same patients, against its LightGBM and logistic regression | **+0.042** [0.040, 0.045] and **+0.091** [0.087, 0.096], 25 of 25 runs each | Same paired method | [YAIB_BENCHMARK](YAIB_BENCHMARK.md) |
| A second US database: YAIB MIMIC-IV sepsis | **0.860 AUROC**; **+0.025** [0.021, 0.028] over the benchmark's GRU, higher on 25 of 25 runs | The eICU recipe run unchanged, nothing tuned on MIMIC-IV; the GRU reproduced its published 0.836 | [YAIB_BENCHMARK](YAIB_BENCHMARK.md) |
| ICU detector (all 40 CinC variables) | **0.846 AUROC** on 8,062 unseen patients | Gain over the previous detector registered before the run | [README](../README.md) |
| Shipped vitals detector | **0.800 AUROC, ECE 0.003** on 6,852 held-out patients | Calibrated: a risk score means what it says | [README](../README.md), [CALIBRATION_RESOLUTION](CALIBRATION_RESOLUTION.md) |
| Before treatment, MIMIC-IV | **+0.022 AUROC** [0.016, 0.027] over the benchmark's GRU on hours before the first antibiotic | No credit for noticing care already started; 20.5% of septic stays flagged before their first antibiotic at a 15% false-alarm budget | [MIIV_CLINICAL](MIIV_CLINICAL.md) |
| A different hospital | **0.68–0.70 AUROC** | Trained at one hospital, scored at another; the honest number for a new site | [README](../README.md), [TRANSFER](TRANSFER.md) |

Why it can be trusted: the benchmark design was frozen before any test data was scored, each
test run was scored once, and the comparison is against the benchmark authors' own models on the
same patients rather than our own baselines. The AI agents that searched for improvements only
ever saw validation data ([YAIB_BENCHMARK](YAIB_BENCHMARK.md)).

## What we say isn't done, before we're asked

- **No live hospital deployment and no regulatory clearance.** AegisOS is a validated research
  platform, not a cleared clinical product.
- **Multi-site performance is the open problem.** At a hospital the model wasn't trained on,
  accuracy drops to 0.68–0.70.
- **Older patients are served worse.** On MIMIC-IV, patients 80 and over get more false alarms
  and fewer catches than patients 45–64, the same pattern the CinC [subgroup audit](SUBGROUP_AUDIT.md)
  found. No accuracy gap by race or sex survives correction, and the model beats YAIB's GRU in
  every group ([MIIV_CLINICAL](MIIV_CLINICAL.md)). A fix is planned, not done.
- **Early warning is the hard part.** Scored only on hours before the first antibiotic, the model
  still beats YAIB's GRU (+0.022 AUROC), but at a 15% false-alarm budget it flags only 20.5% of
  septic stays before their first antibiotic.
- **Alert burden in a live workflow isn't measured.** [SYSTEM_REPLAY](SYSTEM_REPLAY.md) replays
  held-out stays through the paging system, which is not the same as a measured rate in a
  hospital.

## What we ask an office for

Congressional offices generally don't endorse a specific product, so we ask for support of the
work, introductions and review, and let the office name the form.

| Ask | Why it matters |
|---|---|
| A letter of support for grant and program applications | Federal reviewers and hospital research boards rarely back a student team without one |
| Introductions to federal programs working on sepsis, such as BARDA, ARPA-H, the CDC's hospital sepsis work and CMS's sepsis quality measure | The funding and evaluation paths from a research model into hospitals |
| Introductions to hospitals that could host a pilot | Multi-site testing and a measured alert burden, our two largest gaps |
| A staff contact who reviews our milestones | An outside check that keeps any support current as results come in |

## What we provide in return

- A one-page brief written for staff, built from this file.
- The full validation reports and code in this repository. The benchmark is public, so anyone
  the office trusts can rerun our comparison.
- Live demo access, and references from the clinicians and researchers reviewing the work.
- A short update each time a result lands, starting with the timing and subgroup analyses.
- A staff briefing on sepsis alert fatigue and the evidence on deployed sepsis tools.
- Draft wording for a letter of support, which the office edits or replaces.

## What we never claim

- A live hospital deployment, regulatory clearance or a measured alert rate.
- "External validation" for the 0.808. It is a held-out public benchmark, not a different
  hospital; the different-hospital number is 0.68–0.70.
- Results that don't exist yet, such as subgroup or before-treatment results on eICU, or a fixed age gap.
- That an office endorsed or supports the work, unless it said so and agreed to how we describe
  it.
