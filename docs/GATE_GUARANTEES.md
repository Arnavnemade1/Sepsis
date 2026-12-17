# What the AegisOS gate guarantees

Every action in AegisOS passes through one gate: the kernel checks the caller's capabilities
against the syscall table before a handler runs, and the paging policy is proven by Z3 before a page
leaves. This file states, in plain words and in Z3, what that gate guarantees about the AI agent
(Dr. Aegis) and about pages, and what it does not. One command checks all of it:

```
python -m backend.aegis.gate_check --out evidence.json
```

It exits 0 when every claimed property is proven, 1 when one fails (the record names the
counterexample), and 2 when the checked sources don't match their manifest. **It exits 0:** ten
properties are proven and two are stated as not guaranteed.

## The guarantees

| | Guarantee, in plain words | Status |
|---|---|---|
| **Access policy** (`kernel/policy.py`) | | |
| P1 | A guest can reach no write or egress syscall, except the declared public ones | Proven |
| P2 | No role holds a capability above its privilege ring | Proven |
| P3 | Nobody may both prescribe and rewrite the safety policy | Proven |
| P4 | Break-glass never grants a forbidden capability the role didn't already hold | Proven |
| P5 | Dr. Aegis never holds a capability its clinician lacks, nor a denied one | Proven |
| P6 | Every mutating syscall needs a ring 1 or higher capability unless declared public | Proven |
| **The agent** (`kernel/guarantees.py`) | | |
| G1 | Dr. Aegis can take exactly the actions published in [`agent_reach.json`](../artifacts/aegis/agent_reach.json) for each role it acts for, and no others | Proven |
| G2 | No action the agent can reach, for any role, changes what a patient receives | Proven |
| **Pages** (`kernel/guarantees.py`) | | |
| G3a | One clinician gets at most 12 non-P1 pages about different cases in any hour | Proven, and 12 is reachable |
| G3b | One clinician gets at most 4 P3 or P4 pages in any hour | Proven, and 4 is reachable |
| G3c | P1 pages have no rate cap | Stated, by design: review must never block care |
| G3d | Nothing caps the total pages of a unit per hour | Stated: not guaranteed |

### How each is proven

Each property's negation goes to Z3 with free variables over the policy's own tables. `unsat` is the
proof. `sat` returns the exact witness: the role, capability, syscall or action that breaks it.

- **G1, which actions are reachable.** An action is one of the 58 write or egress syscalls in the
  ABI table, or one of seven actions a route refines with a capability of its own. Those seven are
  the four trap syscalls (`treat`, `escalate`, `crisis`, `clear`), the orchestrator's `govern` with
  `treat` or `protocol`, and the orchestrator's drill, which ends in an order. Each needs both its
  route's capability and its own. Z3 is asked for a role and an action the agent can reach that
  the published table leaves out. The table is regenerated only by a human commit, so a grant that
  widens what the agent can do fails G1 until someone reviews and publishes it. Today the agent can
  take 42 actions for an attending, 34 for a chief, 29 for a nurse, 13 for a pharmacist, 11 for a
  remote specialist, 7 for an interface account and 5 for a guest.
- **G2, no treatment action.** A treatment action is any action needing `order:treat`, `order:clear`
  or `order:approve_protocol`. Z3 is asked for a role and a reachable action needing one of them.
- **G3, rate limits.** Every page is already proven against the paging invariants before it is
  sent (`paging/policy.py`). Two of them bound volume: `consecutive` (nobody is paged twice within
  300 seconds for different cases, unless it's a P1 with no alternative) and `workload` (a P3 or P4
  never goes to someone who got more than 3 pages in the last hour). Z3 shows that 13 such pages in
  an hour, or 5 P3 or P4 pages, cannot satisfy them. It also shows that 12 and 4 can, so the bounds
  are not vacuous. The bounds follow the hospital's settings: a 600-second window gives 6.

## How the agent lost the ability to order treatment

The first run of G2 failed. Acting for an attending, Dr. Aegis could call `treat` (dispatch fluids,
a vasopressor dose and an antibiotic once the drug-safety cage certified them) and `clear` (rewrite
an active order). That was by design: the agent got its clinician's capabilities minus a deny-set of
accountability functions, and a check asserted that "for an attending the agent may order
treatment." The master plan asks for the opposite, and Arnav approved the change. Making G2 true
took three changes, each found by following the proof into the code:

1. **The deny-set.** `rbac.AGENT_DENY` now holds `order:treat`, `order:clear` and
   `order:approve_protocol`, so the agent never holds them, whoever it acts for.
2. **The orchestrator.** `POST /aegis/orchestrator/govern` needed only `order:escalate`, yet with
   action `treat` or `protocol` it applies a certified order, and its drill ends in one. A chief's
   agent could have ordered treatment through it without any treatment capability. Both now need
   `order:treat` on top of their route's capability (`rbac.GOVERN_CAP`, `rbac.SCENARIO_CAP`), as the
   trap syscalls already did, and G1 and G2 model them.
3. **Audit mode.** The gate ships in audit mode, where a refusal is journalled but the call is
   still served, because the public pages don't send session tokens yet. In that mode the first two
   changes would only have been logged. Audit mode now refuses the agent any capability in the
   deny-set (`Gate.enforcing`). The agent never arrives over HTTP, so no page breaks, and a guest's
   agent on the public demo is still served everything else audit mode serves.

`kernel/verify_agent_treatment.py` drives the real route handlers as the attending's agent, in both
audit and enforce mode. It checks 15 things: every treatment path is refused to the agent, the
attending keeps each one, the agent can still escalate, and the public demo is unchanged. The
users check now reads "for an attending the agent may not order, rewrite or approve treatment."

## What is not covered

- **For humans, the gate still only audits.** Until the web pages send session tokens, a person's
  refused call is journalled and served. The proofs say what enforce mode allows. Switching
  deployment to `AEGIS_GATE_MODE=enforce` is the remaining readiness step, and it needs the pages to
  sign in first.
- **G2 covers the treatment paths the code refines with a capability.** A new handler that applied
  an order without such a check would not be seen by the proof. The manifest covers `gate.py` and
  the governance routes, so editing them forces a human review, and `verify_agent_treatment`
  exercises the real handlers.
- **G1 and G2 prove what the gate would allow, not that every call goes through the gate.** That
  is tested, not proven, by `verify_gate` (24 checks) and `verify_abi`.
- **G3 counts pages per clinician.** A unit-wide cap, and limits across a swarm of agents, are
  later work.
- **Every proof is over finite tables** (7 roles, the capability set, 198 syscalls). They could also
  be enumerated by hand; Z3 adds one formal statement per property and the counterexample.

## How Forge calls it, and why it can't change it

`gate_check` hashes every file the proofs read or rely on: the proofs, the policy tables, the
syscall table, the users module, the gate, the governance routes, the paging policy, the published
agent table and itself. It compares those hashes with
[`gate_manifest.json`](../artifacts/aegis/gate_manifest.json) and refuses to give a verdict if any
file differs. A caller such as Forge passes `--expect-manifest <sha256>`, the digest of the manifest
it reviewed. Editing a proof, a policy table or the manifest then changes that digest, and the run is
refused until a human commits the change and the caller pins the new digest. Forge runs the check and
reads the record. It has no path to change what is checked.

`python -m backend.aegis.kernel.verify_guarantees` runs 13 checks of this machinery: planted holes
must be found with the right witness, clean policies must be proven, the page bounds must follow the
settings and be reachable, and an edited policy file must be refused by name.
