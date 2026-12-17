"""Checks for ``backend/aegis/agentd.py``: synthetic, no model and no patient data.

Run with ``python -m backend.aegis.verify_agentd``. Each check plants the failure it
is about and must see the runtime catch it; the clean path must match the paging OS's
own episode replay (``backend/ml/system_replay.replay_system``) page for page.
"""
from __future__ import annotations

import json
import sys
from typing import Callable, Dict, List, Sequence

import numpy as np

from backend.aegis import agentd as A
from backend.ml import system_replay as SR

PINNED = "stub:detector#000000000001"


class StubDetector(A.DetectorAgent):
    """Publishes a given index series; explains every hour with one stub reason."""

    def __init__(self, did: str = PINNED) -> None:
        A.Agent.__init__(self)
        self.did = did
        self.beds: Dict[str, Dict[str, np.ndarray]] = {}

    @property
    def detector_id(self) -> str:
        return self.did

    def admit(self, bed: str, index: np.ndarray, shock: np.ndarray) -> np.ndarray:  # type: ignore[override]
        self.beds[bed] = {"p": np.asarray(index, float), "index": np.asarray(index, float),
                          "shock": np.asarray(shock, bool)}
        return self.beds[bed]["p"]

    def explain(self, bed: str, i: int, k: int = 3) -> List[Dict[str, object]]:
        return [{"feature": "stub", "push": "up", "contribution": float(self.beds[bed]["index"][i])}]


class Always(A.AlarmAgent):
    name = "alarm-always"

    def on_observation(self, o: A.Observation) -> None:
        super().on_observation(o)
        try:
            self.rt.propose(self, o.bed, o.hour, A.DE.PAGE)
        except A.Refused:
            pass


def series(seed: int, n_beds: int = 6, hours: int = 72):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_beds):
        walk = np.clip(0.4 + np.cumsum(rng.normal(0, 0.08, hours)), 0, 1)
        shock = rng.random(hours) < 0.08
        out.append((walk, shock))
    return out


def run(beds, role: str = "rn.patel", alarm_cls=A.AlarmAgent, stop_at=None, settings=None,
        pinned: str = PINNED, det: A.DetectorAgent = None):
    rt, human = A.build(pinned, nurse=role, n_beds=len(beds), ring=100_000)
    if settings is not None:
        rt.settings = settings
    det = det or StubDetector()
    rt.spawn(det, human)
    alarm = alarm_cls()
    rt.spawn(alarm, human)
    names = [f"w0-b{k}" for k in range(len(beds))]
    for name, (idx, sh) in zip(names, beds):
        det.admit(name, idx, sh)
    n = max(len(i) for i, _ in beds)
    for h in range(n):
        if stop_at is not None and h == stop_at:
            rt.procs.signal(alarm.pid, A.SIGTERM)
        for name in names:
            det.tick(name, h)
        for name in names:
            rt.end_hour(name)
    for name in names:
        rt.discharge(name)
    pages = [[(p["hour"], p["priority"]) for p in rt.pages.get(nm, [])] for nm in names]
    return rt, pages


def reference(beds, page_active_h: float = 4.0):
    out = []
    for idx, sh in beds:
        s = SR.Stay(subject=1, hours=np.arange(len(idx), dtype=float), p=np.clip(idx, 1e-6, 1 - 1e-6), shock=sh)
        out.append([(p.hour, p.priority) for p in SR.replay_system(s, idx, page_active_h).pages])
    return out


CHECKS: List[tuple] = []


def check(name: str) -> Callable:
    def deco(fn: Callable[[], bool]) -> Callable[[], bool]:
        CHECKS.append((name, fn))
        return fn
    return deco


@check("clean path: the agents' pages equal the paging OS's episode replay, on 5 random wards")
def _conformance() -> bool:
    for seed in range(5):
        beds = series(seed)
        _, pages = run(beds)
        if pages != reference(beds) or not any(pages):
            return False
    return True


@check("every page is journaled with its rule, reasons, certificate and gate decision; the chain verifies")
def _explained() -> bool:
    rt, pages = run(series(11))
    ent = [e for e in rt.journal.entries if e.event in ("page", "page.upgrade")]
    ok = all(e.detail["rule"]["action"] and e.detail["reasons"] and e.detail["certificate"]["certified"]
             and e.detail["gate"]["capability"] == A.PAGE_CAP for e in ent)
    return ok and len(ent) == sum(len(p) for p in pages) + rt.count.get("page.upgrade", 0) \
        and rt.journal.verify()["ok"]


@check("an agent acting for an attending, chief, nurse, pharmacist or remote specialist cannot order, clear or approve treatment")
def _no_treatment() -> bool:
    for user in ("dr.alvarez", "dr.whitfield", "rn.patel", "rx.chen", "dr.lindqvist"):
        rt, human = A.build(PINNED, nurse=user, ring=10_000)
        ag = A.AlarmAgent()
        rt.spawn(ag, human)
        for cap in ("order:treat", "order:clear", "order:approve_protocol"):
            try:
                rt.syscall(ag, cap, "planted")
                return False
            except A.Refused as exc:
                if exc.errno != "EPERM":
                    return False
    return True


@check("CONTROL: the same agent may still escalate (the gate is not refusing everything)")
def _may_escalate() -> bool:
    rt, human = A.build(PINNED, nurse="dr.alvarez", ring=10_000)
    ag = A.AlarmAgent()
    rt.spawn(ag, human)
    rt.syscall(ag, "order:escalate", "control")
    return True


@check("a page the rule did not call for is refused (ENORULE); the pages sent are unchanged")
def _no_extra() -> bool:
    beds = series(3)
    rt, pages = run(beds, alarm_cls=Always)
    return pages == reference(beds) and rt.count.get("refused.ENORULE", 0) > 0


@check("an alarm agent stopped with SIGTERM cannot silence an alarm: the kernel sends what the rule owes")
def _fallback() -> bool:
    beds = series(4)
    rt, pages = run(beds, stop_at=10)
    return pages == reference(beds) and rt.count.get("fallback", 0) > 0


@check("an agent acting for someone without page:raise is refused (EPERM) and the kernel still pages")
def _no_page_cap() -> bool:
    beds = series(5)
    rt, human = A.build(PINNED, nurse="rn.patel", n_beds=len(beds), ring=100_000)
    det = StubDetector()
    rt.spawn(det, human)
    guest = A.AlarmAgent()
    from backend.aegis.kernel.users import GUEST
    rt.spawn(guest, GUEST)
    names = [f"w0-b{k}" for k in range(len(beds))]
    for nm, (idx, sh) in zip(names, beds):
        det.admit(nm, idx, sh)
    for h in range(len(beds[0][0])):
        for nm in names:
            det.tick(nm, h)
        for nm in names:
            rt.end_hour(nm)
    got = [[(p["hour"], p["priority"]) for p in rt.pages.get(nm, [])] for nm in names]
    return got == reference(beds) and rt.count.get("refused.EPERM", 0) > 0 and rt.count.get("fallback", 0) > 0


@check("a detector that is not the pinned one is refused at spawn (EPINNED)")
def _pinned() -> bool:
    try:
        run(series(6), det=StubDetector("stub:other#999"))
        return False
    except A.Refused as exc:
        return exc.errno == "EPINNED"


@check("only the running detector may publish observations (EPERM)")
def _observe_only_detector() -> bool:
    rt, human = A.build(PINNED, ring=10_000)
    ag = A.AlarmAgent()
    rt.spawn(ag, human)
    try:
        rt.observe(ag, A.Observation("w0-b0", 0.0, 0.9, 0.95, 2))
        return False
    except A.Refused as exc:
        return exc.errno == "EPERM"


@check("a paging policy that breaks an invariant (P1 rings 120 s) holds every P1 page; none is sent")
def _uncertified() -> bool:
    bad = json.loads(json.dumps(A.POL.DEFAULT_SETTINGS))
    bad["ack_timeout_s"]["1"] = 120
    beds = series(7)
    rt, pages = run(beds, settings=bad)
    return rt.count.get("held", 0) > 0 and not any(p == 1 for pg in pages for _, p in pg)


@check("an edited journal entry breaks the chain")
def _tamper() -> bool:
    rt, _ = run(series(8))
    if not rt.journal.verify()["ok"]:
        return False
    e = next(x for x in rt.journal.entries if x.event == "page")
    e.detail["rule"]["index"] = 0.01
    return not rt.journal.verify()["ok"]


@check("the runtime refuses a gate that is not enforcing")
def _enforce_only() -> bool:
    rt, _ = A.build(PINNED, ring=10_000)
    rt.gate.mode = "audit"
    try:
        A.Runtime(rt.users, rt.gate, rt.journal, rt.procs, PINNED)
        return False
    except ValueError:
        return True


STORE = "f" * 64
NEW = "stub:detector#000000000002"


def forge_verdicts(subject: str = NEW, store: str = STORE, failed: str = ""):
    """Verdicts shaped like ``services.verify`` ``Verdict.to_dict()``, with their evidence."""
    evidence, verdicts = {}, []
    for check in A.DEPLOY_REQUIRES:
        ev = {"subject": subject if check in A.MODEL_CHECKS else "aegis@pinned", "check": check}
        evidence[check] = ev
        verdicts.append({"check": check, "passed": check != failed, "reasons": [], "evidence": A.evidence_digest(ev),
                         "store": {"digest": store, "approved": True, "version": 1}, "journal": {"seq": 1}})
    return verdicts, evidence


def deploy_with(verdicts, evidence, admitted: bool = False) -> str:
    rt, human = A.build(PINNED, ring=10_000)
    old = StubDetector()
    rt.spawn(old, human)
    if admitted:
        old.admit("w0-b0", np.array([0.1]), np.array([False]))
        old.tick("w0-b0", 0)
    try:
        rt.deploy(StubDetector(NEW), verdicts, evidence, STORE, human)
    except A.Refused as exc:
        return exc.errno
    deployed = rt.pinned == NEW and any(e.event == "detector.deploy" for e in rt.journal.entries)
    try:                                          # the replaced detector can publish nothing
        rt.observe(old, A.Observation("w0-b1", 0.0, 0.5, 0.5, 2))
        return "OLD_STILL_PUBLISHES"
    except A.Refused:
        return "DEPLOYED" if deployed else "NOT_RECORDED"


@check("deploy: a detector Forge's frozen layer passed on every required check replaces the old one")
def _deploy_ok() -> bool:
    return deploy_with(*forge_verdicts()) == "DEPLOYED"


@check("deploy refused (EVERIFY): a required check missing, failed, from another store, or on other evidence")
def _deploy_refused() -> bool:
    v, e = forge_verdicts()
    missing = deploy_with([x for x in v if x["check"] != "subgroup.noninferiority"], e)
    failed = deploy_with(*forge_verdicts(failed="subgroup.noninferiority"))
    other_store = deploy_with(*forge_verdicts(store="0" * 64))
    v2, e2 = forge_verdicts()
    e2["split.fingerprint"] = dict(e2["split.fingerprint"], leaked=True)
    edited = deploy_with(v2, e2)
    return [missing, failed, other_store, edited] == ["EVERIFY"] * 4


@check("deploy refused (EVERIFY): the verdicts judged a different model")
def _deploy_wrong_subject() -> bool:
    return deploy_with(*forge_verdicts(subject="stub:some-other#3")) == "EVERIFY"


@check("deploy refused (EBUSY) while a patient is being scored")
def _deploy_busy() -> bool:
    return deploy_with(*forge_verdicts(), admitted=True) == "EBUSY"


def main(argv: Sequence[str] = ()) -> int:
    failed = 0
    for name, fn in CHECKS:
        try:
            ok = bool(fn())
        except Exception as exc:  # a crash is a failure, with its reason
            ok, name = False, f"{name} [{type(exc).__name__}: {exc}]"
        failed += not ok
        print(("PASS " if ok else "FAIL ") + name)
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
