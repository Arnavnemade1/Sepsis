"""Checks ``kernel/guarantees.py`` and ``gate_check``: planted holes must be found, clean policies proven.

python -m backend.aegis.kernel.verify_guarantees
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

from backend.aegis import gate_check as GC
from backend.aegis.kernel import guarantees as G
from backend.aegis.kernel.abi import ABI
from backend.aegis.rbac import GRANTS


def main() -> int:
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if not ok and detail else ""))
        if not ok:
            fails.append(name)

    abi = ABI.load()
    caps = G._agent_caps(GRANTS)
    table = G.reach_table(abi, caps)

    def prove(**kw):
        return {r["property"]: r for r in G.prove_agent(abi, **kw)}

    clean = prove(published=table, agent_caps={r: c - G.TREATMENT_CAPS for r, c in caps.items()})
    check("an agent stripped of treatment capabilities is proven never to treat",
          clean["agent_never_treats"]["proven"])
    check("the action table enumerated from the policy is proven complete",
          prove(published=table)["agent_actions_published"]["proven"])

    leaky = {r: c - G.TREATMENT_CAPS for r, c in caps.items()}
    leaky["nurse"] = leaky["nurse"] | {"order:treat"} | {e.cap for e in abi.entries
                                                        if (e.method, e.path) == G.SYSCALL_ROUTE}
    p = prove(published=G.reach_table(abi, leaky), agent_caps=leaky)["agent_never_treats"]
    check("a nurse's agent given order:treat is caught, and the witness names it",
          not p["proven"] and p["counterexample"]["role"] == "nurse"
          and p["counterexample"]["capability"] == "order:treat", str(p.get("counterexample")))

    route_cap = next(e.cap for e in abi.entries if (e.method, e.path) == G.SYSCALL_ROUTE)
    no_route = {r: c - {route_cap} for r, c in leaky.items()}
    check("a trap syscall needs the syscall route's capability as well as its own",
          "trap.treat" not in G.reach_table(abi, no_route)["nurse"] or route_cap == "order:treat")

    role = next(r for r, v in table.items() if v)
    missing = dict(table, **{role: table[role][1:]})
    p = prove(published=missing)["agent_actions_published"]
    check("an action left out of the published table is caught, and the witness names it",
          not p["proven"] and p["counterexample"]["action"] == table[role][0]
          and p["counterexample"]["role"] == role, str(p.get("counterexample")))
    extra = dict(table, guest=table["guest"] + ["no.such.action"])
    p = prove(published=extra)["agent_actions_published"]
    check("a published action the policy no longer allows is reported stale, not as a hole",
          p["proven"] and p["stale_published"].get("guest") == ["no.such.action"])

    rates = {r["property"]: r for r in G.prove_page_rates()}
    check("12 different-case pages per hour is the proven, reachable bound at a 300 s window",
          rates["distinct_case_pages_per_hour"]["proven"] and rates["distinct_case_pages_per_hour"]["pages_refuted"] == 13)
    check("4 P3/P4 pages per hour is the proven, reachable bound at a workload limit of 3",
          rates["p3_p4_pages_per_hour"]["proven"] and rates["p3_p4_pages_per_hour"]["pages_refuted"] == 5)
    r600 = {r["property"]: r for r in G.prove_page_rates({"consecutive_window_s": 600, "workload_max_per_hour": 5})}
    check("the bounds follow the settings (600 s window -> 6, limit 5 -> 6)",
          r600["distinct_case_pages_per_hour"]["pages_refuted"] == 7 and r600["p3_p4_pages_per_hour"]["pages_refuted"] == 7
          and r600["distinct_case_pages_per_hour"]["proven"] and r600["p3_p4_pages_per_hour"]["proven"])
    check("uncapped P1 and unit totals are stated, never claimed",
          rates["p1_pages_uncapped"]["proven"] is None and rates["unit_pages_uncapped"]["proven"] is None)

    tmp = tempfile.mkdtemp()
    try:
        for f in GC.COVERED:
            os.makedirs(os.path.dirname(os.path.join(tmp, f)), exist_ok=True)
            shutil.copy(os.path.join(GC.ROOT, f), os.path.join(tmp, f))
        os.makedirs(os.path.join(tmp, os.path.dirname(GC.MANIFEST)), exist_ok=True)
        with open(os.path.join(tmp, GC.MANIFEST), "w") as fh:
            json.dump({"files": GC.hashes(tmp)}, fh)
        ok = GC.check_manifest(tmp)
        check("matching sources pass the manifest", ok["ok"])
        check("the caller's pinned digest is enforced",
              not GC.check_manifest(tmp, expect="0" * 64)["ok"] and GC.check_manifest(tmp, expect=ok["manifest_sha256"])["ok"])
        with open(os.path.join(tmp, "backend/aegis/rbac.py"), "a") as fh:
            fh.write("\n# a quiet edit\n")
        bad = GC.check_manifest(tmp)
        check("an edited policy file is refused and named", not bad["ok"] and bad["changed"] == ["backend/aegis/rbac.py"])
    finally:
        shutil.rmtree(tmp)

    print(f"{'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
