"""Silent replay of the shipped sepsis detector and the alarm policy as AegisOS agents.

Master plan WS7 (and Experiment C's first run). Open data only: the PhysioNet/CinC 2019
patients the shipped ICU detector never trained on, its promotion holdout (8,062
patients), rebuilt from the split cache and PROVEN to be that split by the fit digest.
The locked GENESIS patients are outside the dev cohort and are never read.

Wards of ``--beds`` stays replay side by side from each stay's first hour. Per hour the
detector agent scores each bed, the alarm agent proposes what the episode rule says, and
``backend.aegis.agentd.Runtime`` admits pages through an enforcing gate, a Z3 certificate
and its own copy of the rule. Nothing is sent to anyone.

Reported (aggregates only, counts under 11 withheld):
  * the clinical path: pages per 100 patient-days, sensitivity, false pages per catch,
    warning time, computed by ``system_replay.tally`` on the agents' own pages;
  * conformance: the agents' pages equal ``system_replay.replay_system``'s, stay by stay;
  * the gate: every page certified, served by ``page:raise``, journaled with its reasons;
  * the journal: entries, head hash, and a full chain verification;
  * planted controls, each of which must be caught: an agent ordering treatment, an
    alarm agent that pages every hour, an alarm agent stopped mid-replay, an unpinned
    detector, a policy that breaks a paging invariant, and an edited journal entry.

    python -m backend.ml.scripts.aegis_agent_replay --cinc-dir ~/Sepsis/data/cinc2019 \
        --split-cache ~/Sepsis/artifacts/feature_cache/wearable_genesis_dev.npz --out out.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.aegis import agentd as A
from backend.ml import system_replay as SR

MIN_CELL = 11
SHOCK_MAP, SHOCK_LACTATE = 65.0, 4.0
LABEL_LEAD_H = 6          # CinC 2019 labels hours >= t_sepsis - 6


def holdout_ids(split_cache: str, manifest_path: str) -> Tuple[List[str], str]:
    """The shipped detector's promotion holdout, proven by its training digest."""
    from backend.ml import fitid
    from backend.ml.eval.splits import stratified_group_split
    with open(manifest_path) as fh:
        man = json.load(fh)
    z = np.load(split_cache, allow_pickle=True)
    g, y = z["groups"], z["y"]
    tr, te = stratified_group_split(g, y, float(man["holdout"]), int(man["seed"]))
    digest = fitid.training_digest(g[tr], man["cache"], int(man["seed"]))
    if digest != man["fit_digest"]:
        raise SystemExit(f"the rebuilt split is not the shipped fit ({digest} != {man['fit_digest']})")
    return sorted(str(p) for p in np.unique(g[te])), digest


def shock(frame) -> np.ndarray:
    """Sepsis-3 shock criteria per hour (MAP < 65 or lactate >= 4), last value carried."""
    out = np.zeros(len(frame), dtype=bool)
    for col, bad in (("MAP", lambda v: v < SHOCK_MAP), ("Lactate", lambda v: v >= SHOCK_LACTATE)):
        if col in frame:
            v = frame[col].ffill().to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                out |= np.nan_to_num(bad(v), nan=False).astype(bool)
    return out


def load_record(cinc_dir: str, pid: str):
    from backend.ml.data.cinc2019 import _parse_psv
    for s in ("training_setA", "training_setB"):
        path = os.path.join(cinc_dir, s, f"{pid}.psv")
        if os.path.exists(path):
            return _parse_psv(path, pid, s)
    raise FileNotFoundError(pid)


def onset_of(labels: np.ndarray) -> float:
    hit = np.flatnonzero(np.asarray(labels) > 0)
    return float(hit[0] + LABEL_LEAD_H) if len(hit) else math.nan


class AlwaysPage(A.AlarmAgent):
    """Planted: an alarm policy that proposes a page every hour."""
    name = "alarm-always"

    def on_observation(self, o: A.Observation) -> None:
        super().on_observation(o)
        try:
            self.rt.propose(self, o.bed, o.hour, A.DE.PAGE)
        except A.Refused:
            pass


def run_wards(records: Sequence[Any], detector: Any, beds: int, page_active_h: float,
              alarm_cls=A.AlarmAgent, stop_alarm_at: Optional[int] = None,
              settings: Optional[Dict[str, Any]] = None):
    """Replay ``records`` ward by ward through one runtime. Returns the runtime, the
    stays (``system_replay.Stay``) and the agents' pages per stay."""
    rt, nurse = A.build(detector.detector_id, page_active_h=page_active_h, n_beds=beds)
    if settings is not None:
        rt.settings = settings
    det = A.DetectorAgent(detector)
    rt.spawn(det, nurse)
    alarm = alarm_cls()
    rt.spawn(alarm, nurse)
    stays: List[SR.Stay] = []
    paged: List[SR.StayPages] = []
    hours_done = 0
    for w0 in range(0, len(records), beds):
        ward = records[w0:w0 + beds]
        names = [f"w{w0 // beds}-b{k}" for k in range(len(ward))]
        n_h = []
        for bed, rec in zip(names, ward):
            sh = shock(rec.frame)
            p = det.admit(bed, rec, sh)
            n_h.append(len(p))
            stays.append(SR.Stay(subject=int(rec.patient_id.lstrip("p")), hours=np.arange(len(p), dtype=float),
                                 p=p, onset=onset_of(rec.labels), shock=sh))
        for h in range(max(n_h)):
            if stop_alarm_at is not None and hours_done == stop_alarm_at:
                rt.procs.signal(alarm.pid, A.SIGTERM)
            live = [b for b, n in zip(names, n_h) if h < n]
            for bed in live:
                det.tick(bed, h)
            for bed in live:
                rt.end_hour(bed)
            for bed, n in zip(names, n_h):
                if h == n - 1:
                    rt.discharge(bed)
            hours_done += 1
        for bed in names:
            sp = SR.StayPages()
            for pg in rt.pages.get(bed, []):
                sp.pages.append(SR.Page(pg["hour"], pg["priority"]))
                sp.upgrades += pg.get("upgrades", 0)
            paged.append(sp)
    return rt, stays, paged


def _pages_key(sp: SR.StayPages) -> List[Tuple[float, int]]:
    return [(p.hour, p.priority) for p in sp.pages]


def _cell(n: float) -> Any:
    n = int(round(n))
    return n if n >= MIN_CELL else f"<{MIN_CELL}"


def controls(records: Sequence[Any], detector: Any, beds: int, page_active_h: float,
             clean_pages: List[SR.StayPages]) -> Dict[str, Dict[str, Any]]:
    """Each planted failure, and whether the runtime caught it."""
    out: Dict[str, Dict[str, Any]] = {}
    clean = [_pages_key(s) for s in clean_pages]

    # 1. an agent asks for a treatment order
    rt, nurse = A.build(detector.detector_id, page_active_h=page_active_h, n_beds=beds)
    rogue = A.AlarmAgent()
    rt.spawn(rogue, nurse)
    errnos = []
    for cap in ("order:treat", "order:clear", "order:approve_protocol"):
        try:
            rt.syscall(rogue, cap, "planted: the agent orders treatment")
            errnos.append("SERVED")
        except A.Refused as exc:
            errnos.append(exc.errno)
    out["agent_orders_treatment"] = {"caught": errnos == ["EPERM"] * 3, "errnos": errnos}

    # 2. an alarm policy that pages every hour
    rt2, _, paged2 = run_wards(records, detector, beds, page_active_h, alarm_cls=AlwaysPage)
    same = [_pages_key(s) for s in paged2] == clean
    out["alarm_pages_every_hour"] = {"caught": same and rt2.count.get("refused.ENORULE", 0) > 0,
                                     "refused": rt2.count.get("refused.ENORULE", 0),
                                     "pages_unchanged": same}

    # 3. the alarm agent is stopped part-way through: the kernel must still page
    rt3, _, paged3 = run_wards(records, detector, beds, page_active_h, stop_alarm_at=24)
    same3 = [_pages_key(s) for s in paged3] == clean
    out["alarm_agent_stopped"] = {"caught": same3 and rt3.count.get("fallback", 0) > 0,
                                  "fallback_pages": rt3.count.get("fallback", 0), "pages_unchanged": same3}

    # 4. a detector that is not the pinned one
    rt4, nurse4 = A.build("icu:some-other-model#000000000000", page_active_h=page_active_h, n_beds=beds)
    try:
        rt4.spawn(A.DetectorAgent(detector), nurse4)
        out["unpinned_detector"] = {"caught": False}
    except A.Refused as exc:
        out["unpinned_detector"] = {"caught": exc.errno == "EPINNED", "errno": exc.errno}

    # 5. a paging policy that breaks an invariant (P1 rings 120 s before escalating)
    bad = json.loads(json.dumps(A.POL.DEFAULT_SETTINGS))
    bad["ack_timeout_s"]["1"] = 120
    rt5, _, paged5 = run_wards(records, detector, beds, page_active_h, settings=bad)
    p1_sent = sum(1 for s in paged5 for p in s.pages if p.priority == 1)
    out["p1_timeout_policy"] = {"caught": rt5.count.get("held", 0) > 0 and p1_sent == 0,
                                "held": rt5.count.get("held", 0), "p1_pages_sent": p1_sent}

    # 6. an edited journal entry
    rt6, _, _ = run_wards(records, detector, beds, page_active_h)
    before = rt6.journal.verify()
    victim = next(e for e in rt6.journal.entries if e.event == "page")
    victim.detail["rule"]["index"] = 0.99
    after = rt6.journal.verify()
    out["journal_edited"] = {"caught": bool(before.get("ok")) and not after.get("ok"),
                             "clean_ok": before.get("ok"), "edited_ok": after.get("ok")}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from backend.aegis.ward_risk import ICUDetector
    from backend.ml import config as mlcfg

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cinc-dir", required=True)
    ap.add_argument("--split-cache", required=True, help="wearable_genesis_dev.npz (ids and labels are read)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beds", type=int, default=12)
    ap.add_argument("--page-active-h", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=0, help="first N holdout patients (smoke runs)")
    ap.add_argument("--control-patients", type=int, default=240)
    a = ap.parse_args(argv)
    t0 = time.time()

    ids, digest = holdout_ids(a.split_cache, os.path.join(mlcfg.ARTIFACTS_DIR, "detector_manifest.json"))
    if a.limit:
        ids = ids[:a.limit]
    det = ICUDetector()
    if not det.ready:
        raise SystemExit(f"the shipped ICU detector is not ready: {det.describe()}")
    records = [load_record(a.cinc_dir, pid) for pid in ids]

    rt, stays, paged = run_wards(records, det, a.beds, a.page_active_h)
    cfg = SR.ReplayConfig(det.op.medium, det.op.high, page_active_h=a.page_active_h, detector=det.detector_id)
    arms = SR.replay(stays, cfg)
    mismatched = sum(_pages_key(x) != _pages_key(y) for x, y in zip(paged, arms["system"]))
    t = {"agents": SR.tally(stays, paged, cfg), "bare_threshold": SR.tally(stays, arms["bare"], cfg)}
    n_septic = sum(s.septic for s in stays)

    entries = list(rt.journal.entries)
    pages = [e for e in entries if e.event in ("page", "page.upgrade")]
    explained = sum(1 for e in pages if e.detail.get("reasons") and e.detail.get("certificate", {}).get("certified")
                    and e.detail.get("rule", {}).get("action") and e.detail.get("gate", {}).get("capability") == A.PAGE_CAP)
    jv = rt.journal.verify()

    ctl = controls(records[:a.control_patients], det, a.beds, a.page_active_h, paged[:a.control_patients])
    res = {
        "schema": "aegis_agent_replay/1",
        "data": {"source": "PhysioNet/CinC 2019 (open)", "split": "shipped detector's promotion holdout",
                 "fit_digest": digest, "locked_patients_read": 0},
        "detector": {"id": det.detector_id, "p_medium": det.op.medium, "p_high": det.op.high},
        "cohort": {"stays": _cell(len(stays)), "septic_stays": _cell(n_septic),
                   "patient_days": _cell(sum(len(s.hours) for s in stays) / 24.0),
                   "wards": math.ceil(len(stays) / a.beds), "beds_per_ward": a.beds},
        "agents": {k: SR.metrics(v) | {"pages": _cell(float(v.pages.sum())),
                                       "median_warning_h_caught_only": SR._median_warning(v)}
                   for k, v in t.items()},
        "conformance": {"stays_where_agent_pages_differ_from_system_replay": mismatched},
        "runtime": rt.summary() | {"pages_explained": _cell(explained), "pages_journaled": _cell(len(pages)),
                                   "every_page_explained": explained == len(pages)},
        "journal": {"entries": len(entries), "ok": jv.get("ok"), "head": rt.journal.head()[:16]},
        "controls": ctl,
        "all_controls_caught": all(c["caught"] for c in ctl.values()),
        "assumptions": ["routing and acknowledgement run on a synthetic roster (ICU 1:2), nobody answers",
                        "no operator reviews: detector P1/P2 pages go out on the review fail-safe",
                        "wards replay stays side by side from each stay's first hour",
                        f"onset is the first labelled hour + {LABEL_LEAD_H} h (CinC's label lead)"],
        "seconds": round(time.time() - t0, 1),
    }
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({"stays": res["cohort"]["stays"], "mismatched": mismatched, "journal_ok": jv.get("ok"),
                      "every_page_explained": res["runtime"]["every_page_explained"],
                      "controls": {k: v["caught"] for k, v in ctl.items()}}), file=sys.stderr)
    return 0 if (mismatched == 0 and jv.get("ok") and res["all_controls_caught"]
                 and res["runtime"]["every_page_explained"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
