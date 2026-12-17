# What the AegisOS gate guarantees

Every action in AegisOS passes through one gate: the kernel checks the caller's capabilities
against the syscall table before a handler runs, and the paging policy is proven by Z3 before a page
leaves. This file states, in plain words and in Z3, what that gate guarantees about the AI agent
(Dr. Aegis) and about pages, and what it does not. One command checks all of it:

```
python -m backend.aegis.gate_check --out evidence.json
```

It exits 0 when every claimed property is proven, 1 when one fails (the record names the
counterexample), and 2 when the checked sources don't match their manifest.

**Today it exits 1.** Eleven of twelve properties are proven or stated. One fails: an agent acting
for an attending can order treatment. See [the open gap](#the-open-gap-agents-can-order-treatment).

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
| G2 | No action the agent can reach, for any role, changes what a patient receives | **Fails** |
| **Pages** (`kernel/guarantees.py`) | | |
| G3a | One clinician gets at most 12 non-P1 pages about different cases in any hour | Proven, and 12 is reachable |
| G3b | One clinician gets at most 4 P3 or P4 pages in any hour | Proven, and 4 is reachable |
| G3c | P1 pages have no rate cap | Stated, by design: review must never block care |
| G3d | Nothing caps the total pages of a unit per hour | Stated: not guaranteed |

### How each is proven

Each property's negation goes to Z3 with free variables over the policy's own tables. `unsat` is the
proof. `sat` returns the exact witness: the role, capability, syscall or action that breaks it.

- **G1, which actions are reachable.** An action is one of the 58 write or egress syscalls in the
  ABI table, or one of the four trap syscalls (`treat`, `escalate`, `crisis`, `clear`). The agent
  reaches a trap through its `syscall` tool, which needs both the syscall route's capability and the
  trap's own. Z3 is asked for a role and an action the agent can reach that the published table
  leaves out. The table is regenerated only by a human commit, so a grant that widens what the agent
  can do fails G1 until someone reviews and publishes it. Today the agent can take 44 actions for an
  attending, 34 for a chief, 29 for a nurse, 13 for a pharmacist, 11 for a remote specialist, 7 for
  an interface account and 5 for a guest.
- **G2, no treatment action.** A treatment action is any action needing `order:treat`, `order:clear`
  or `order:approve_protocol`. Z3 is asked for a role and a reachable action needing one of them.
- **G3, rate limits.** Every page is already proven against the paging invariants before it is
  sent (`paging/policy.py`). Two of them bound volume: `consecutive` (nobody is paged twice within
  300 seconds for different cases, unless it's a P1 with no alternative) and `workload` (a P3 or P4
  never goes to someone who got more than 3 pages in the last hour). Z3 shows that 13 such pages in
  an hour, or 5 P3 or P4 pages, cannot satisfy them. It also shows that 12 and 4 can, so the bounds
  are not vacuous. The bounds follow the hospital's settings: a 600-second window gives 6.

## The open gap: agents can order treatment

Acting for an attending, Dr. Aegis can call two trap syscalls that change what a patient receives:

| Action | Capability | What it does |
|---|---|---|
| `trap.treat` | `order:treat` | Dispatches a treatment protocol (fluid rate, vasopressor dose, antibiotic) once the drug-safety cage certifies it |
| `trap.clear` | `order:clear` | Rewrites a patient's active order |

This is by design today: the agent gets its clinician's capabilities minus a deny-set
(`rbac.AGENT_DENY`), and the deny-set holds accountability functions (break-glass, session
administration, interface configuration), not treatment. A check in `kernel/verify_users.py` asserts
it: "for an attending the agent may order treatment." The master plan asks for the opposite: the
gate should guarantee that no treatment action exists for an agent.

The fix is one line: add the three treatment capabilities to `AGENT_DENY`. G2 then proves, and the
`verify_users` check flips from "may order treatment" to "may not". It is waiting on a decision,
because it removes something the agent can do now.

## What is not covered

- **G1 and G2 prove what the gate would allow, not that every call goes through the gate.** That
  is tested, not proven, by `verify_gate` (23 checks) and `verify_abi`.
- **G3 counts pages per clinician.** A unit-wide cap, and limits across a swarm of agents, are
  later work.
- **Every proof is over finite tables** (7 roles, the capability set, 198 syscalls). They could also
  be enumerated by hand; Z3 adds one formal statement per property and the counterexample.

## How Forge calls it, and why it can't change it

`gate_check` hashes every file the proofs read: the proofs, the policy tables, the syscall table, the
users module, the paging policy, the published agent table and itself. It compares those hashes with
[`gate_manifest.json`](../artifacts/aegis/gate_manifest.json) and refuses to give a verdict if any
file differs. A caller such as Forge passes `--expect-manifest <sha256>`, the digest of the manifest
it reviewed. Editing a proof, a policy table or the manifest then changes that digest, and the run is
refused until a human commits the change and the caller pins the new digest. Forge runs the check and
reads the record. It has no path to change what is checked.

`python -m backend.aegis.kernel.verify_guarantees` runs 13 checks of this machinery: planted holes
must be found with the right witness, clean policies must be proven, the page bounds must follow the
settings and be reachable, and an edited policy file must be refused by name.
