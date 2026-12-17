"""Checks, through the real route handlers, that the agent can't order treatment in any gate mode.

G2 (``kernel/guarantees.py``) proves it over the policy tables. This drives the code those tables
describe: the trap syscall, the orchestrator's ``govern`` and its drill, as Dr. Aegis acting for an
attending, in the audit mode the gate ships in and in enforce mode. The attending keeps every one,
and the agent keeps escalating.

python -m backend.aegis.kernel.verify_agent_treatment
"""
from __future__ import annotations

import asyncio
import sys


def main() -> int:
    from backend.aegis import server as S
    from backend.api.routes import governance as R
    from backend.api.schemas import GovernIn, SyscallIn

    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if not ok and detail else ""))
        if not ok:
            fails.append(name)

    human = S.USERS.credential(S.USERS.login("dr.alvarez")[0])
    agent = S.USERS.agent_credential(human)
    guest_agent = S.USERS.agent_credential(None)
    bed = (getattr(S.cluster, "node_ids", []) or ["node_0"])[0]

    def as_(cred, fn):
        t = S._CURRENT_CRED.set(cred)
        try:
            return fn()
        finally:
            S._CURRENT_CRED.reset(t)

    govern = lambda action: lambda: R.orchestrator_govern(  # noqa: E731
        GovernIn(action=action, target=bed, layer="bed", payload={}))
    syscall = lambda name: lambda: asyncio.run(R.aegis_syscall(SyscallIn(syscall=name, bed=bed)))  # noqa: E731
    mode0 = S.GATE.mode
    try:
        for mode in ("audit", "enforce"):
            S.GATE.mode = mode
            for action in ("treat", "protocol"):
                r = as_(agent, govern(action))
                check(f"{mode}: the agent can't govern {action}",
                      r.get("errno") == "EPERM" and r.get("capability") == "order:treat", str(r)[:120])
            r = as_(agent, lambda: R.orchestrator_scenario(bed))
            check(f"{mode}: the agent can't run the drill that ends in an order", r.get("errno") == "EPERM", str(r)[:120])
            for name in ("treat", "clear"):
                r = as_(agent, syscall(name))
                check(f"{mode}: the agent's {name} syscall is refused", r.get("allowed") is False, str(r)[:120])
            r = as_(human, govern("treat"))
            check(f"{mode}: the attending can still govern treat", r.get("errno") != "EPERM", str(r)[:120])
            r = as_(agent, govern("escalate"))
            check(f"{mode}: CONTROL: the agent can still govern escalate", r.get("errno") != "EPERM", str(r)[:120])
        S.GATE.mode = "audit"
        d = S.GATE.decide(guest_agent, S.ABI_TABLE.resolve("POST", "/aegis/scenarios/reset"))
        check("audit: a guest's agent is still served what audit serves everyone (the public demo)", d.served)
    finally:
        S.GATE.mode = mode0

    print(f"{'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
