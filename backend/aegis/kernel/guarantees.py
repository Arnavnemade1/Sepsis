"""What the AegisOS gate guarantees about its agent and its pages, stated in Z3.

``kernel/policy.py`` proves the access policy (P1-P6). This module adds the three statements
the master plan asks of the gate, in the same style: each property's NEGATION is handed to Z3
with free variables, ``unsat`` is the proof, and ``sat`` returns the exact witness.

  G1  agent_actions_published   ∃ r s. reach(r, s) ∧ acts(s) ∧ ¬published(r, s)
      Dr. Aegis, acting for role r, can take exactly the actions published in
      ``artifacts/aegis/agent_reach.json`` and no others. An action is a write or egress
      syscall in the ABI table, or an action a route refines with a capability of its own:
      a trap syscall (treat, escalate, crisis, clear) through ``/aegis/syscall``, and the
      orchestrator's order-applying ``govern`` actions and drill. Each needs both its route's
      capability and its own.
  G2  agent_never_treats        ∃ r s. reach(r, s) ∧ treatment(s)
      No action the agent can reach, for any role, changes what a patient receives:
      no syscall needing ``order:treat``, ``order:clear`` or ``order:approve_protocol``.
  G3  page_rates_bounded        (bounded model over one hour, one clinician)
      a. pages about different cases, none of them P1, number at most ⌈3600 / window⌉;
      b. P3 and P4 pages number at most the workload limit + 1.
      Both follow from the paging invariants ``consecutive`` and ``workload`` that
      ``paging/policy.py`` proves for every page before it is sent; Z3 shows that one more
      page than the bound cannot satisfy them.

HONEST SCOPE. G1 and G2 are finite-domain proofs over the policy tables and the capability
sets the running code computes (``users.agent_caps``). They prove what the gate would allow,
not that every call goes through the gate (that is ``verify_gate`` and ``verify_abi``, by
test). G3 bounds pages per clinician only. P1 pages have no rate cap by design (review must
never block care), and nothing caps the total pages of a unit: both are stated as not
guaranteed rather than left unsaid.
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional

from z3 import And, BoolSort, Const, EnumSort, Function, If, Not, Real, Solver, Sum, sat, unsat

from backend.aegis.rbac import GOVERN_CAP, GRANTS, SCENARIO_CAP, SYSCALL_CAP
from backend.aegis.z3lock import z3_guarded

TREATMENT_CAPS = frozenset({"order:treat", "order:clear", "order:approve_protocol"})
SYSCALL_ROUTE = ("POST", "/aegis/syscall")
GOVERN_ROUTE = ("POST", "/aegis/orchestrator/govern")
SCENARIO_ROUTE = ("POST", "/aegis/orchestrator/scenario")
REACH_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                          "artifacts", "aegis", "agent_reach.json")
HOUR_S = 3600.0


class Action:
    """One thing the agent could do: an ABI write/egress route, or a trap syscall."""

    def __init__(self, name: str, cap: str, route_cap: Optional[str] = None):
        self.name, self.cap, self.route_cap = name, cap, route_cap or cap


def actions(abi: Any) -> List[Action]:
    """Every write and egress syscall in the ABI table, plus each action a route refines with a
    capability of its own: the trap syscalls, and the orchestrator's order-applying actions."""
    out = [Action(e.name, e.cap) for e in abi.entries if e.klass in ("write", "egress")]
    by_route = {(e.method, e.path): e for e in abi.entries}
    refined = [(SYSCALL_ROUTE, "trap", sorted(SYSCALL_CAP.items())),
               (GOVERN_ROUTE, "govern", sorted(GOVERN_CAP.items())),
               (SCENARIO_ROUTE, "scenario", [("order", SCENARIO_CAP)])]
    for key, prefix, items in refined:
        route = by_route.get(key)
        for act, cap in items:
            out.append(Action(f"{prefix}.{act}", cap, route.cap if route is not None else cap))
    return out


def reach_table(abi: Any, agent_caps: Dict[str, frozenset]) -> Dict[str, List[str]]:
    """What the agent can do for each role, enumerated (the table G1 is proven against)."""
    return {r: sorted(a.name for a in actions(abi) if a.cap in caps and a.route_cap in caps)
            for r, caps in sorted(agent_caps.items())}


def load_published(path: str = REACH_PATH) -> Dict[str, List[str]]:
    with open(path) as fh:
        return json.load(fh)["roles"]


def _agent_caps(grants: Dict[str, frozenset]) -> Dict[str, frozenset]:
    from backend.aegis.kernel import users as _u
    return {r: _u.agent_caps(r) for r in grants}


@z3_guarded
def prove_agent(abi: Any, published: Optional[Dict[str, List[str]]] = None,
                grants: Optional[Dict[str, frozenset]] = None,
                agent_caps: Optional[Dict[str, frozenset]] = None,
                treatment_caps: Iterable[str] = TREATMENT_CAPS) -> List[Dict[str, Any]]:
    """Prove G1 and G2. The overrides let the check suite plant a hole and require it to be found."""
    grants = GRANTS if grants is None else grants
    agent_caps = _agent_caps(grants) if agent_caps is None else agent_caps
    published = load_published() if published is None else published
    treatment_caps = frozenset(treatment_caps)
    acts = actions(abi)
    roles = sorted(agent_caps)
    caps = sorted({c for g in agent_caps.values() for c in g} | {a.cap for a in acts}
                  | {a.route_cap for a in acts} | treatment_caps)
    k = uuid.uuid4().hex[:10]                      # Z3 enum names are global: fresh per proof
    RoleS, role_c = EnumSort(f"GRole{k}", [f"gr{k}_{r}" for r in roles])
    CapS, cap_c = EnumSort(f"GCap{k}", [f"gc{k}_{i}" for i in range(len(caps))])
    ActS, act_c = EnumSort(f"GAct{k}", [f"ga{k}_{i}" for i in range(len(acts))])
    R, C, A = dict(zip(roles, role_c)), dict(zip(caps, cap_c)), dict(zip(range(len(acts)), act_c))
    agent = Function(f"agent{k}", RoleS, CapS, BoolSort())
    needs = Function(f"needs{k}", ActS, CapS)
    route = Function(f"route{k}", ActS, CapS)
    pub = Function(f"published{k}", RoleS, ActS, BoolSort())
    treats = Function(f"treatment{k}", CapS, BoolSort())
    base: List[Any] = []
    for r in roles:
        on = set(published.get(r, []))
        for c in caps:
            base.append(agent(R[r], C[c]) == (c in agent_caps.get(r, frozenset())))
        for i, a in enumerate(acts):
            base.append(pub(R[r], A[i]) == (a.name in on))
    for i, a in enumerate(acts):
        base += [needs(A[i]) == C[a.cap], route(A[i]) == C[a.route_cap]]
    for c in caps:
        base.append(treats(C[c]) == (c in treatment_caps))
    r, s = Const("r", RoleS), Const("s", ActS)
    reach = And(agent(r, needs(s)), agent(r, route(s)))
    rname = {str(v): n for n, v in R.items()}
    aname = {str(v): acts[i] for i, v in A.items()}
    out = []
    for name, claim, neg in (
            ("agent_actions_published",
             "Dr. Aegis can take exactly the published actions for each role, and no others",
             And(reach, Not(pub(r, s)))),
            ("agent_never_treats",
             "no action the agent can reach, for any role, changes what a patient receives",
             And(reach, treats(needs(s))))):
        t0 = time.perf_counter()
        sol = Solver()
        sol.add(*base)
        sol.add(neg)
        res = sol.check()
        row: Dict[str, Any] = {"property": name, "claim": claim, "proven": res == unsat, "z3": str(res),
                               "ms": round((time.perf_counter() - t0) * 1000, 1)}
        if res == sat:
            m = sol.model()
            act = aname[str(m.eval(s, model_completion=True))]
            row["counterexample"] = {"role": rname[str(m.eval(r, model_completion=True))],
                                     "action": act.name, "capability": act.cap}
        out.append(row)
    table = reach_table(abi, agent_caps)
    stale = {ro: sorted(set(published.get(ro, [])) - set(table.get(ro, []))) for ro in roles}
    out[0]["stale_published"] = {ro: v for ro, v in stale.items() if v}
    return out


@z3_guarded
def prove_page_rates(settings: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Prove G3: one page more than each bound cannot satisfy the per-page invariants."""
    from backend.aegis.paging.policy import DEFAULT_SETTINGS
    st = DEFAULT_SETTINGS if settings is None else settings
    window, limit = float(st["consecutive_window_s"]), int(st["workload_max_per_hour"])
    rows = []

    def solve(n, cons):
        sol = Solver()
        t = [Real(f"t{i}_{uuid.uuid4().hex[:6]}") for i in range(n)]
        sol.add(*[And(x >= 0, x < HOUR_S) for x in t])
        sol.add(*[t[i] < t[i + 1] for i in range(n - 1)])
        sol.add(*cons(t))
        return sol.check()

    def check(name, claim, n, cons):
        t0 = time.perf_counter()
        res = solve(n, cons)
        # tight: the bound itself is reachable, so the proof is not vacuous
        tight = solve(n - 1, cons) == sat
        rows.append({"property": name, "claim": claim, "proven": res == unsat and tight, "z3": str(res),
                     "pages_refuted": n, "bound_reachable": tight,
                     "ms": round((time.perf_counter() - t0) * 1000, 1)})

    bound_a = math.ceil(HOUR_S / window) if window > 0 else None
    if bound_a is None:
        rows.append({"property": "distinct_case_pages_per_hour", "proven": False, "z3": "n/a",
                     "claim": "no bound: the consecutive window is 0"})
    else:
        check("distinct_case_pages_per_hour",
              f"one clinician gets at most {bound_a} non-P1 pages about different cases in any hour",
              bound_a + 1, lambda t: [t[i + 1] - t[i] >= window for i in range(len(t) - 1)])
    check("p3_p4_pages_per_hour",
          f"one clinician gets at most {limit + 1} P3/P4 pages in any hour",
          limit + 2, lambda t: [Sum([If(And(t[i] < t[j], t[i] > t[j] - HOUR_S), 1, 0) for i in range(len(t))])
                                <= limit for j in range(len(t))])
    rows.append({"property": "p1_pages_uncapped", "proven": None, "z3": "n/a",
                 "claim": "P1 pages have no rate cap, by design: review must never block care"})
    rows.append({"property": "unit_pages_uncapped", "proven": None, "z3": "n/a",
                 "claim": "nothing caps the total pages of a unit per hour; not guaranteed"})
    return rows


def prove_all(abi: Any) -> Dict[str, Any]:
    """G1-G3, each row marked with its group; ``proven`` None means stated, not claimed."""
    t0 = time.perf_counter()
    rows = [dict(r, group="agent") for r in prove_agent(abi)] + \
           [dict(r, group="pages") for r in prove_page_rates()]
    return {"properties": rows, "sound": all(r["proven"] is not False for r in rows),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}
