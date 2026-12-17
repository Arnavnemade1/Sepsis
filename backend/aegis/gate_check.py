"""The gate check runner: every proof about the AegisOS gate, run on sources that match a manifest.

It runs the kernel access-policy proofs (``kernel/policy.py``, P1-P6) and the gate guarantees
(``kernel/guarantees.py``, G1-G3), and writes one evidence record. Before any proof runs, it
hashes every file the proofs read or depend on and compares them with
``artifacts/aegis/gate_manifest.json``. A mismatch is refused (exit 2) with the changed files
named, so a verdict is only ever given for the reviewed sources.

Forge calls it and cannot change what it checks. A caller pins the manifest's own sha256 with
``--expect-manifest``: editing a proof, a policy table or the manifest itself then changes the
digest, and the run is refused until a human commits the change and the caller re-pins it.

Exit codes: 0 every claimed property proven; 1 a property failed (the record names the
counterexample); 2 the sources or the manifest don't match.

python -m backend.aegis.gate_check [--out evidence.json] [--expect-manifest <sha256>]
python -m backend.aegis.gate_check --write-manifest     # a human, then commit
python -m backend.aegis.gate_check --write-reach        # a human, then commit
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MANIFEST = "artifacts/aegis/gate_manifest.json"
REACH = "artifacts/aegis/agent_reach.json"
COVERED = (
    "backend/aegis/gate_check.py",
    "backend/aegis/kernel/guarantees.py",
    "backend/aegis/kernel/policy.py",
    "backend/aegis/kernel/abi.py",
    "backend/aegis/kernel/abi_table.json",
    "backend/aegis/kernel/gate.py",
    "backend/api/routes/governance.py",
    "backend/aegis/kernel/users.py",
    "backend/aegis/rbac.py",
    "backend/aegis/paging/policy.py",
    "backend/aegis/z3lock.py",
    REACH,
)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def hashes(root: str = ROOT) -> Dict[str, str]:
    return {p: sha256(os.path.join(root, p)) for p in COVERED}


def check_manifest(root: str = ROOT, expect: Optional[str] = None) -> Dict[str, Any]:
    """Compare the covered files with the manifest, and the manifest with a pinned digest."""
    mpath = os.path.join(root, MANIFEST)
    if not os.path.exists(mpath):
        return {"ok": False, "error": f"no manifest at {MANIFEST}"}
    digest = sha256(mpath)
    if expect is not None and digest != expect:
        return {"ok": False, "manifest_sha256": digest,
                "error": "the manifest is not the one the caller pinned"}
    with open(mpath) as fh:
        want = json.load(fh)["files"]
    have = hashes(root)
    changed = sorted(p for p in set(want) | set(have) if want.get(p) != have.get(p))
    return {"ok": not changed, "manifest_sha256": digest, "changed": changed}


def run_proofs() -> List[Dict[str, Any]]:
    from backend.aegis.kernel.abi import ABI
    from backend.aegis.kernel.guarantees import prove_all
    from backend.aegis.kernel.policy import prove_kernel_policy

    abi = ABI.load()
    kp = prove_kernel_policy(abi)
    rows = [dict(r, group="access") for r in kp.get("properties", [])]
    if kp.get("error"):
        rows.append({"group": "access", "property": "kernel_policy", "proven": False, "error": kp["error"]})
    return rows + prove_all(abi)["properties"]


def evidence(root: str = ROOT, expect: Optional[str] = None) -> Dict[str, Any]:
    import z3

    t0 = time.time()
    man = check_manifest(root, expect)
    rec: Dict[str, Any] = {"schema": "aegis_gate_evidence/1", "z3": z3.get_version_string(),
                           "manifest": man, "files": hashes(root) if man.get("changed") is not None else {}}
    if not man["ok"]:
        rec.update(verdict="refused", exit=2)
        return rec
    rows = run_proofs()
    failed = [r["property"] for r in rows if r.get("proven") is False]
    rec.update(properties=rows, failed=failed, verdict="proven" if not failed else "failed",
               exit=0 if not failed else 1, seconds=round(time.time() - t0, 2))
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="write the evidence record here")
    ap.add_argument("--expect-manifest", help="the manifest sha256 the caller pinned")
    ap.add_argument("--write-manifest", action="store_true", help="re-hash the covered files (human use)")
    ap.add_argument("--write-reach", action="store_true", help="regenerate the agent action table (human use)")
    a = ap.parse_args(argv)
    if a.write_reach:
        from backend.aegis.kernel.abi import ABI
        from backend.aegis.kernel import guarantees as G
        with open(os.path.join(ROOT, REACH)) as fh:
            doc = json.load(fh)
        doc["roles"] = G.reach_table(ABI.load(), G._agent_caps(G.GRANTS))
        with open(os.path.join(ROOT, REACH), "w") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
        print(f"wrote {REACH}; review the diff and commit it")
    if a.write_manifest:
        with open(os.path.join(ROOT, MANIFEST), "w") as fh:
            json.dump({"schema": "aegis_gate_manifest/1",
                       "about": "sha256 of every file the gate proofs read. Regenerated only by a human "
                                "commit; gate_check refuses to run on sources that differ.",
                       "files": hashes()}, fh, indent=1)
            fh.write("\n")
        print(f"wrote {MANIFEST} sha256 {sha256(os.path.join(ROOT, MANIFEST))}")
    if a.write_reach or a.write_manifest:
        return 0
    rec = evidence(expect=a.expect_manifest)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
    for r in rec.get("properties", []):
        mark = {True: "PROVEN", False: "FAILED", None: "STATED"}[r.get("proven")]
        cx = f"  counterexample: {r['counterexample']}" if r.get("counterexample") else ""
        print(f"{mark:7} {r['group']:7} {r['property']}{cx}")
    if rec["verdict"] == "refused":
        print(f"REFUSED: {rec['manifest'].get('error') or 'changed: ' + ', '.join(rec['manifest']['changed'])}")
    else:
        print(f"{rec['verdict'].upper()}: {len(rec['properties'])} properties, {len(rec['failed'])} failed")
    return rec["exit"]


if __name__ == "__main__":
    raise SystemExit(main())
