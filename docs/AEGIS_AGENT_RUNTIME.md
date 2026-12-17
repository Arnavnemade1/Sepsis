# The AegisOS agent runtime

AegisOS now runs its sepsis detector and its alarm policy as agents. The agents propose,
and the kernel decides what reaches a clinician. This is master plan workstream 7, and the
first run of Experiment C (silent replay). Nothing in it sends a real page.

Code: `backend/aegis/agentd.py`. Checks: `backend/aegis/verify_agentd.py` (16, in
`make verify-os`). Replay: `backend/ml/scripts/aegis_agent_replay.py`. Results:
`artifacts/aegis/agent_replay_cinc.json`.

## How it works

An agent is a supervised process in the kernel's process table. It holds an agent
credential: the permissions of the clinician it acts for, minus the agent deny list. The
gate guarantees in `docs/GATE_GUARANTEES.md` prove that this leaves no treatment action.
Everything an agent changes goes through the runtime. The runtime asks an enforcing gate
for the permission and writes the outcome, served or refused, to the hash-chained journal.

There are two agents:

- **Detector.** Scores each bed's hour with the shipped ICU detector. It can't page. It
  publishes an observation, and only the pinned detector may do that.
- **Alarm policy.** Runs the paging OS's episode rule (`paging/detector_episode.step`)
  and proposes a page, an upgrade or a re-cross note.

The kernel keeps its own copy of every bed's episode, driven by the same observations
through the same frozen rule. So it knows what each hour calls for:

- **No extra pages.** A proposal the rule didn't call for is refused (`ENORULE`).
- **No silenced alarms.** If the rule owed an action and no running agent proposed it, the
  kernel sends it itself and journals it as a fallback. An agent that crashes, stalls or
  is stopped can't hide an alarm.
- **Certified or held.** Every page needs a Z3 certificate from `paging/policy.certify`
  over its dispatch facts. An uncertified page is held, never sent.
- **Explained.** The journal entry for a page records the probability and risk index, the
  line, the detector's top three reasons for that hour (LightGBM's exact per-prediction
  contributions), the rule action and episode state, the certificate, who was paged and
  the gate's decision.

A page goes to a clinician, who decides. No agent can order, clear or approve treatment.

## Deployment: only what Forge's frozen layer passed

`Runtime.deploy` replaces the running detector only when Forge's verification layer
(`services/verify` in the Forge repository) has passed every required check for the new
one. The required checks are its `model` adoption kind (split fingerprint,
validation-only selection, subgroup non-inferiority) and its `aegis_deploy` kind (gate
guarantees, agent scope). Each verdict must:

- have passed;
- come from the approved check store whose digest AegisOS pins;
- match the evidence handed over, recomputed with Forge's own digest.

A model check's evidence must also name the new detector as its `subject`. Anything
missing or wrong is refused (`EVERIFY`) and journaled, and the old detector keeps running.
Deployment happens only between patients, so no stay is scored by two models.

## Results: the shipped detector, replayed as agents

The data is PhysioNet/CinC 2019 (open). The patients are the shipped detector's
promotion holdout, rebuilt from the split cache and proven to be that split by its
training digest (`7fbbdd0ad322`): 8,062 stays the detector never trained on, 607 of them
septic, over 13,038 patient-days. The locked GENESIS patients were not read. The
detector is `icu:lgbm-all40~platt#7fbbdd0ad322` at its own operating point. Stays replay
in wards of 12 beds.

| | Agents (the paging OS) | A bare threshold, same scores |
|---|---|---|
| Pages per 100 patient-days | 16.8 | 21.7 |
| Septic stays paged in the 48 h before onset | 49.9% | 51.7% |
| False pages per caught case | 5.7 | 7.3 |
| Median warning, caught cases | 13 h | 16 h |
| Warned at least 6 h ahead | 33.9% | 36.2% |

The episode rule sends 23% fewer pages than a bare threshold, for 1.8 points of
sensitivity. That trade belongs to the rule, which `docs/SYSTEM_REPLAY.md` measures. The
point here is that the agents run it exactly: their pages match `system_replay`'s system
arm on every one of the 8,062 stays.

The runtime and journal:

- 2,186 pages and 203 upgrades, every one certified and explained.
- Median Z3 certification time 1.0 ms.
- 2,395 journal entries, and the whole chain verifies.

## Planted failures, on real records

Each control runs on the first 240 holdout patients, and every one was caught:

| Plant | What happened |
|---|---|
| The agent orders, clears or approves treatment | Refused, `EPERM` ×3 |
| An alarm agent that pages every hour | 8,950 proposals refused, pages unchanged |
| The alarm agent stopped after a day | The kernel sent the 68 owed pages, pages unchanged |
| A detector that isn't the pinned one | Refused at spawn, `EPINNED` |
| A paging policy that lets a P1 ring 120 s | 33 P1 pages held, none sent |
| One journal entry edited | The chain no longer verifies |

## What this doesn't show

- **Routing is synthetic.** Routing and acknowledgement run on an ICU 1:2 roster, and
  nobody answers. Detector P1 and P2 pages in the ICU need operator review. With no
  operator in a replay, they go out on the review fail-safe, which the policy allows.
- **Shared clock.** Wards replay stays side by side from each stay's first hour, not on
  a real clock.
- **Onset.** The onset is the first labelled hour plus 6 h, because of CinC's label lead.
- **One rule.** The kernel enforces one rule exactly. A learned alarm-timing policy
  (workstream 5) would need a wider envelope, such as a proven per-bed page cap, stated
  and checked before it runs.
- **Unsigned verdicts.** Deployment checks that a verdict matches its evidence, not who
  produced it.
- **Which model.** This replays the CinC ward detector. The YAIB eICU model (0.803) hasn't
  been replayed as agents. Its patient data stays on the AWS worker.

## Running it

```
make verify-os                                    # includes verify_agentd
python -m backend.ml.scripts.aegis_agent_replay \
    --cinc-dir data/cinc2019 \
    --split-cache artifacts/feature_cache/wearable_genesis_dev.npz \
    --out agent_replay.json
```

The full replay takes about 2.5 minutes at 1 GB.
