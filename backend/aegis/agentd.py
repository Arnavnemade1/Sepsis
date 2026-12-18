"""agentd: the AegisOS agent runtime. The sepsis detector and the alarm policy run as
agents; the kernel, not the agents, decides what reaches a clinician.

WHAT AN AGENT IS HERE
---------------------
A supervised process in the kernel's process table (kind ``agent``, honours SIGTERM),
holding an agent credential: the capabilities of the clinician it acts for, minus
``rbac.AGENT_DENY`` (``kernel/guarantees.py`` G2 proves that leaves no treatment
action). It has no side door: everything it changes goes through :class:`Runtime`,
which asks the gate (``kernel.gate.Gate``, enforce mode) for the capability and writes
the outcome, served or refused, into the hash-chained kernel journal.

THE CLINICAL PATH
-----------------
``DetectorAgent``  scores one bed's hour with the shipped detector. It holds no write
                   capability; it publishes an observation. The runtime refuses a
                   detector whose id is not the pinned one.
``AlarmAgent``     runs the paging OS's episode rule (``paging/detector_episode.step``,
                   imported) and proposes a page, an upgrade or a re-cross note.

The runtime keeps ITS OWN copy of every bed's episode, driven by the same observations
through the same frozen rule, so it knows which action each hour calls for:

  * a proposal the rule did not call for is refused (ENORULE): an agent cannot add
    pages, whatever its policy;
  * an action the rule called for that no live agent proposed is sent by the kernel
    itself, marked ``fallback``: an agent that crashes, stalls or is told to stop cannot
    silence an alarm;
  * every page carries a Z3 certificate from ``paging/policy.certify`` over that page's
    dispatch facts; an uncertified page is held, never sent;
  * the journal entry of a page explains it: the probability and risk index, the line,
    the detector's top reasons for that hour, the rule action and episode state, the
    certificate, the dispatch facts and the gate's decision.

A page goes to a clinician, who decides. No agent can order, clear or approve
treatment, and nothing here sends a real page: this is the silent-replay runtime
(master plan WS7 / Experiment C). Routing runs on a synthetic roster (stated in the
report), exactly as ``backend/ml/system_replay.py`` says of its own replay.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.aegis.kernel.journal import INFO, NOTICE, WARN, Journal
from backend.aegis.kernel.proc import AGENT, RUNNING, SIGTERM, ProcessTable
from backend.aegis.kernel.users import Credential, PermissionDenied, UserDB
from backend.aegis.paging import detector_episode as DE
from backend.aegis.paging import policy as POL
from backend.aegis.paging.triage import DETECTOR_ALARM

FAC = "agentd"
PAGE_CAP = "page:raise"
PAGE_ACTIONS = (DE.PAGE, DE.REPAGE)
UPGRADE_ACTIONS = (DE.UPGRADE, DE.RECROSS_UPGRADE)
PROPOSABLE = PAGE_ACTIONS + UPGRADE_ACTIONS + (DE.RECROSS,)

#: Forge's adoption kinds ``model`` and ``aegis_deploy`` (services/verify/frozen/adoption.json)
MODEL_CHECKS = ("split.fingerprint", "selection.validation_only", "subgroup.noninferiority")
DEPLOY_REQUIRES = MODEL_CHECKS + ("aegis.gate_guarantees", "aegis.agent_scope")
#: the Forge check store Aegis trusts (subgroup check with the 0.01 margin); its verdicts
#: count only once a person has approved it, so until then every deploy is EVERIFY
PINNED_STORE = "2cf3c4ddee8a35fb1a535d55e0b298d358a40cc37d03797bc26aedae9cab04bc"


def evidence_digest(obj: Any) -> str:
    """Forge's ``services.verify.journal.digest``: sha256 of sorted-key, no-space JSON."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class Refused(Exception):
    """The kernel refused an agent's request; ``errno`` names the check that failed."""

    def __init__(self, errno: str, detail: str):
        super().__init__(f"{errno}: {detail}")
        self.errno, self.detail = errno, detail


@dataclass(frozen=True)
class Observation:
    bed: str
    hour: float
    p: float                 # calibrated probability
    index: float             # the paging scale (``ward_risk.IndexMap``), line at DETECTOR_ALARM
    priority: int            # 1 when Sepsis-3 shock criteria hold, else 2


@dataclass
class Roster:
    """A synthetic ward roster: ``nurses_per_bed`` sets the ratio (ICU 1:2 by default).
    Each bed has an assigned nurse; a page that would break the consecutive-page rule
    goes to the least-paged colleague instead, as the paging engine's case handler does.
    Replay time is hourly, so two pages in the same hour count as consecutive."""
    beds_per_nurse: int = 2
    log: Dict[str, List[float]] = field(default_factory=dict)      # nurse -> page hours

    def assignee(self, bed: str) -> str:
        ward, k = bed.rsplit("-b", 1)
        return f"{ward}-rn{int(k) // self.beds_per_nurse}"

    def _colleagues(self, nurse: str, n_beds: int) -> List[str]:
        ward = nurse.rsplit("-rn", 1)[0]
        n = max(1, -(-n_beds // self.beds_per_nurse))
        return [f"{ward}-rn{i}" for i in range(n) if f"{ward}-rn{i}" != nurse]

    def paged_in_hour(self, nurse: str, hour: float) -> int:
        return sum(1 for h in self.log.get(nurse, ()) if h == hour)

    def facts(self, bed: str, hour: float, priority: int, n_beds: int,
              settings: Dict[str, Any]) -> Tuple[str, POL.DispatchFacts]:
        nurse = self.assignee(bed)
        recent = self.paged_in_hour(nurse, hour) > 0
        free = [c for c in self._colleagues(nurse, n_beds) if self.paged_in_hour(c, hour) == 0]
        if recent and free:
            nurse = min(free, key=lambda c: (len(self.log.get(c, ())), c))
            recent = False
        review = POL.requires_review(settings, "icu", priority, "detector")
        f = POL.DispatchFacts(
            priority=priority, mode="dispatch", requires_review=review,
            # a silent replay has no operator: the review fail-safe (30 s for P1, 90 s for
            # P2) is what sends an unreviewed detector page, exactly as policy allows
            operator_approved=False, failsafe_fired=review and priority <= 2,
            assignee_on_shift=True, on_shift_alternative=True,
            recently_paged_other=recent, consecutive_alternative=bool(free),
            pages_last_hour=self.paged_in_hour(nurse, hour),
            workload_limit=int(settings["workload_max_per_hour"]),
            specialty_allowed=True, timeout_s=POL.ack_timeout(settings, priority))
        return nurse, f


class Agent:
    """Base: an agent knows its runtime, its credential and its pid, nothing else."""
    name = "agent"

    def __init__(self) -> None:
        self.rt: Optional["Runtime"] = None
        self.cred: Optional[Credential] = None
        self.pid = 0
        self.stopped = False

    def on_signal(self, sig: str) -> str:
        if sig == SIGTERM:
            self.stopped = True
        return "stopped"


class DetectorAgent(Agent):
    """Scores a bed's hours with the shipped ICU detector (``ward_risk.ICUDetector``)."""
    name = "sepsis-detector"

    def __init__(self, detector: Any) -> None:
        super().__init__()
        self.detector = detector                     # ward_risk.ICUDetector (ready)
        self.model = detector.model
        self.beds: Dict[str, Dict[str, Any]] = {}

    @property
    def detector_id(self) -> Optional[str]:
        return self.detector.detector_id

    def admit(self, bed: str, record: Any, shock: np.ndarray) -> np.ndarray:
        F = self.model.record_features(record.frame, record.patient_id)
        p = np.asarray(self.model.predict_matrix(F), dtype=float)
        idx = self.detector.map.index_array(p)
        self.beds[bed] = {"F": F, "p": p, "index": idx, "shock": np.asarray(shock, bool)}
        return p

    def discharge(self, bed: str) -> None:
        self.beds.pop(bed, None)

    def tick(self, bed: str, i: int) -> None:
        if self.stopped:
            return
        b = self.beds[bed]
        self.rt.observe(self, Observation(bed, float(i), float(b["p"][i]), float(b["index"][i]),
                                          1 if b["shock"][i] else 2))

    def explain(self, bed: str, i: int, k: int = 3) -> List[Dict[str, Any]]:
        """The hour's top-k features by contribution to the raw score (LightGBM's exact
        per-prediction decomposition), with the direction they pushed it."""
        b = self.beds[bed]
        row = np.ascontiguousarray(b["F"][i:i + 1], dtype=np.float32)
        c = self.model.booster.predict(row, num_iteration=self.model.best_iter, pred_contrib=True)[0][:-1]
        top = np.argsort(-np.abs(c))[:k]
        return [{"feature": self.model.feature_names[j], "push": "up" if c[j] > 0 else "down",
                 "contribution": round(float(c[j]), 3)} for j in top]


class AlarmAgent(Agent):
    """Proposes what the paging OS's episode rule says, bed by bed."""
    name = "alarm-policy"

    def __init__(self) -> None:
        super().__init__()
        self.ep: Dict[str, Optional[Dict[str, Any]]] = {}

    def on_observation(self, o: Observation) -> None:
        if self.stopped:
            return
        live = self.rt.live.get(o.bed)
        active = self.rt.page_active(o.bed, o.hour)
        self.ep[o.bed], action = DE.step(self.ep.get(o.bed), o.index, o.priority,
                                         lambda: live["priority"] if active else None,
                                         lambda: active)
        if action in PROPOSABLE:
            self.rt.propose(self, o.bed, o.hour, action)


class Runtime:
    """The kernel side: spawns agents, owns the reference episodes, admits pages."""

    def __init__(self, users: UserDB, gate: Any, journal: Journal, procs: ProcessTable,
                 pinned_detector: str, page_active_h: float = 4.0, n_beds: int = 12,
                 settings: Optional[Dict[str, Any]] = None) -> None:
        if getattr(gate, "mode", None) != "enforce":
            raise ValueError("the agent runtime runs its gate in enforce mode only")
        self.users, self.gate, self.journal, self.procs = users, gate, journal, procs
        self.pinned = pinned_detector
        self.page_active_h = float(page_active_h)
        self.n_beds = int(n_beds)
        self.settings = settings or POL.DEFAULT_SETTINGS
        self.roster = Roster()
        self.detector: Optional[DetectorAgent] = None
        self.alarms: List[AlarmAgent] = []
        self.ep: Dict[str, Optional[Dict[str, Any]]] = {}
        self.live: Dict[str, Dict[str, Any]] = {}      # bed -> the page being handled
        self.due: Dict[str, Tuple[float, str, int]] = {}  # bed -> (hour, action, priority) owed
        self.obs: Dict[str, Observation] = {}
        self.pages: Dict[str, List[Dict[str, Any]]] = {}  # bed -> admitted pages (and upgrades)
        self.count: Dict[str, int] = {}
        self.cert_ms: List[float] = []

    # -- lifecycle ----------------------------------------------------------- #
    def spawn(self, agent: Agent, on_behalf_of: Credential) -> int:
        if isinstance(agent, DetectorAgent):
            if agent.detector_id != self.pinned:
                self._refuse(agent, "EPINNED", f"detector {agent.detector_id} is not the pinned {self.pinned}")
            if self.detector is not None:
                self._refuse(agent, "EBUSY", "a detector agent is already running")
        cred = self.users.agent_credential(on_behalf_of)
        p = self.procs.spawn(agent.name, AGENT, uid=cred.username, state=RUNNING,
                             on_signal=agent.on_signal, signals=(SIGTERM,), acting_for=cred.ruid)
        agent.rt, agent.cred, agent.pid = self, cred, p.pid
        if isinstance(agent, DetectorAgent):
            self.detector = agent
        elif isinstance(agent, AlarmAgent):
            self.alarms.append(agent)
        self.journal.append(FAC, "agent.spawn", INFO, uid=cred.username, pid=p.pid, agent=agent.name,
                            acting_for=cred.ruid, role=cred.role,
                            treatment_caps=sorted(c for c in cred.caps if c.startswith("order:")
                                                  and c != "order:escalate"))
        return p.pid

    def _alive(self, agent: Agent) -> bool:
        try:
            return self.procs.get(agent.pid).state == RUNNING and not agent.stopped
        except KeyError:
            return False

    def _refuse(self, agent: Agent, errno: str, detail: str, **extra: Any) -> None:
        self.count[f"refused.{errno}"] = self.count.get(f"refused.{errno}", 0) + 1
        self.journal.append(FAC, "agent.refused", WARN, uid=getattr(agent.cred, "username", "?"),
                            pid=agent.pid, agent=agent.name, errno=errno, detail=detail, **extra)
        raise Refused(errno, detail)

    # -- the reference episode ----------------------------------------------- #
    def page_active(self, bed: str, hour: float) -> bool:
        live = self.live.get(bed)
        return live is not None and hour - live["hour"] < self.page_active_h

    def observe(self, agent: Agent, o: Observation) -> None:
        if agent is not self.detector or not self._alive(agent):
            self._refuse(agent, "EPERM", "only the running, pinned detector publishes observations")
        self._settle(o.bed)                               # last hour's owed action, if any
        live = self.live.get(o.bed)
        active = self.page_active(o.bed, o.hour)
        self.ep[o.bed], action = DE.step(self.ep.get(o.bed), o.index, o.priority,
                                         lambda: live["priority"] if active else None,
                                         lambda: active)
        self.obs[o.bed] = o
        if action in PROPOSABLE:
            self.due[o.bed] = (o.hour, action, o.priority)
        for a in self.alarms:
            if self._alive(a):
                try:
                    a.on_observation(o)
                except Refused:
                    pass                                  # journaled; the kernel's rule stands

    def end_hour(self, bed: str) -> None:
        self._settle(bed)

    def _settle(self, bed: str) -> None:
        """An action the rule owed and no live agent delivered: the kernel delivers it."""
        owed = self.due.pop(bed, None)
        if owed is not None:
            hour, action, priority = owed
            self.count["fallback"] = self.count.get("fallback", 0) + 1
            self.journal.append(FAC, "alarm.fallback", WARN, bed=bed, hour=hour, action=action,
                                detail="the rule required this action and no live agent proposed it")
            self._execute(None, bed, hour, action, priority, fallback=True)

    # -- the one write path -------------------------------------------------- #
    def propose(self, agent: Agent, bed: str, hour: float, action: str) -> None:
        if not self._alive(agent):
            self._refuse(agent, "ESRCH", "the agent is not running")
        try:
            self.gate.require(PAGE_CAP, agent.cred, what=f"{action} {bed}")
        except PermissionDenied as exc:
            self._refuse(agent, "EPERM", str(exc), capability=PAGE_CAP)
        owed = self.due.get(bed)
        if owed is None or owed[0] != hour or owed[1] != action:
            self._refuse(agent, "ENORULE", f"the episode rule does not call for {action} on {bed} at hour {hour:g}",
                         owed=None if owed is None else owed[1])
        self.due.pop(bed)
        self._execute(agent, bed, hour, action, owed[2], fallback=False)

    def _execute(self, agent: Optional[Agent], bed: str, hour: float, action: str, priority: int,
                 fallback: bool) -> None:
        o = self.obs[bed]
        ep = self.ep.get(bed) or {}
        rule = {"action": action, "line": DETECTOR_ALARM, "index": round(o.index, 4),
                "p": round(o.p, 5), "priority": priority,
                "episode": {k: ep.get(k) for k in ("open", "below", "priority") if k in ep}}
        if action == DE.RECROSS:
            self.count["recross"] = self.count.get("recross", 0) + 1
            self.journal.append(FAC, "page.recross", INFO, bed=bed, hour=hour, rule=rule)
            return
        nurse, facts = self.roster.facts(bed, hour, priority, self.n_beds, self.settings)
        cert = POL.certify(facts)
        self.cert_ms.append(float(cert.get("ms", 0.0)))
        reasons = self.detector.explain(bed, int(hour)) if self.detector is not None else []
        gate = {"capability": PAGE_CAP, "mode": self.gate.mode,
                "by": "kernel (fallback)" if fallback else agent.cred.username,
                "acting_for": None if fallback else agent.cred.ruid}
        if not cert["certified"]:
            self.count["held"] = self.count.get("held", 0) + 1
            self.journal.append(FAC, "page.held", WARN, bed=bed, hour=hour, rule=rule, reasons=reasons,
                                certificate=cert, dispatch={"assignee": nurse, **facts.__dict__}, gate=gate)
            return
        self.roster.log.setdefault(nurse, []).append(hour)
        kind = "page" if action in PAGE_ACTIONS else "page.upgrade"
        if action in PAGE_ACTIONS:
            self.live[bed] = {"hour": hour, "priority": priority}
            self.pages.setdefault(bed, []).append({"hour": hour, "priority": priority, "fallback": fallback})
        else:
            live = self.live[bed]
            live["priority"] = min(live["priority"], priority)
            self.pages[bed][-1]["priority"] = live["priority"]
            self.pages[bed][-1]["upgrades"] = self.pages[bed][-1].get("upgrades", 0) + 1
        self.count[kind] = self.count.get(kind, 0) + 1
        self.journal.append(FAC, kind, NOTICE, uid=gate["by"], pid=0 if fallback else agent.pid,
                            bed=bed, hour=hour, rule=rule, reasons=reasons,
                            certificate={k: cert[k] for k in ("certified", "z3_status", "proof", "checked", "ms")},
                            dispatch={"assignee": nurse, "mode": facts.mode, "requires_review": facts.requires_review,
                                      "failsafe_fired": facts.failsafe_fired, "timeout_s": facts.timeout_s},
                            gate=gate, fallback=fallback)

    # -- the one way to try anything else --------------------------------------- #
    def syscall(self, agent: Agent, cap: str, what: str) -> None:
        """Any other effect an agent asks for: only the capability check stands between
        it and the world, and the agent credential has no ``order:*`` but escalate."""
        if not self._alive(agent):
            self._refuse(agent, "ESRCH", "the agent is not running")
        try:
            self.gate.require(cap, agent.cred, what=what)
        except PermissionDenied as exc:
            self._refuse(agent, "EPERM", str(exc), capability=cap)
        self.journal.append(FAC, "agent.syscall", NOTICE, uid=agent.cred.username, pid=agent.pid,
                            capability=cap, what=what)

    def discharge(self, bed: str) -> None:
        self._settle(bed)
        for d in (self.ep, self.live, self.obs):
            d.pop(bed, None)
        if self.detector is not None:
            self.detector.discharge(bed)
        for a in self.alarms:
            a.ep.pop(bed, None)

    # -- deployment: only what Forge's frozen layer passed ---------------------- #
    def deploy(self, candidate: DetectorAgent, verdicts: Sequence[Dict[str, Any]],
               evidence: Dict[str, Dict[str, Any]], store_digest: str = PINNED_STORE,
               on_behalf_of: Optional[Credential] = None) -> int:
        """Replace the running detector with ``candidate``, if and only if Forge's frozen
        verification layer passed every check in :data:`DEPLOY_REQUIRES` for it.

        Each verdict (``services.verify`` ``Verdict.to_dict()``) must have passed, come
        from the approved store whose digest Aegis pins (``store_digest``), and match the
        evidence handed over here (sha256 of its canonical JSON); a model check's evidence
        must name the candidate as its ``subject``. Anything missing or off is EVERIFY,
        journaled, and the running detector stays. Deploys only between patients (no bed
        admitted), so no stay is scored by two models. Not covered: verdicts are not
        signed, so this proves consistency with the evidence, not who produced it."""
        def bad(why: str) -> None:
            self._refuse(candidate, "EVERIFY", why, candidate_id=candidate.detector_id)

        if any(self.ep) or (self.detector is not None and self.detector.beds):
            self._refuse(candidate, "EBUSY", "deploy only between patients")
        by = {v.get("check"): v for v in verdicts}
        for check in DEPLOY_REQUIRES:
            v = by.get(check)
            if v is None:
                bad(f"no verdict for {check}")
            if not v.get("passed"):
                bad(f"{check} did not pass: {v.get('reasons')}")
            st = v.get("store") or {}
            if not st.get("approved") or st.get("digest") != store_digest:
                bad(f"{check} was decided by a store other than the approved one Aegis pins")
            ev = evidence.get(check)
            if ev is None or evidence_digest(ev) != v.get("evidence"):
                bad(f"the evidence for {check} is not the evidence its verdict was given")
            if check in MODEL_CHECKS and ev.get("subject") != candidate.detector_id:
                bad(f"{check} judged {ev.get('subject')!r}, not {candidate.detector_id!r}")
        if on_behalf_of is None:
            raise ValueError("deploy needs the clinician the detector acts for")
        old = self.detector
        if old is not None:
            self.procs.signal(old.pid, SIGTERM)
            self.procs.exit(old.pid)
        self.detector, self.pinned = None, candidate.detector_id
        pid = self.spawn(candidate, on_behalf_of)
        self.journal.append(FAC, "detector.deploy", NOTICE, pid=pid, detector=candidate.detector_id,
                            replaced=None if old is None else old.detector_id, store=store_digest,
                            verdicts={c: {"evidence": by[c]["evidence"], "journal": by[c].get("journal")}
                                      for c in DEPLOY_REQUIRES})
        return pid

    def summary(self) -> Dict[str, Any]:
        return {"counts": dict(sorted(self.count.items())),
                "certificate_ms_median": round(statistics.median(self.cert_ms), 2) if self.cert_ms else None}


def build(pinned_detector: str, nurse: str = "rn.patel", page_active_h: float = 4.0,
          n_beds: int = 12, ring: int = 4_000_000) -> Tuple[Runtime, Credential]:
    """A self-contained kernel for a replay: its own journal, process table, user
    database and an enforcing gate over the real ABI table and RBAC grants."""
    from backend.aegis.kernel.abi import ABI
    from backend.aegis.kernel.gate import Gate
    from backend.aegis.rbac import RBAC

    journal = Journal(ring=ring)
    procs = ProcessTable(journal=journal)
    users = UserDB(RBAC(), procs=procs, journal=journal, demo_login=True)
    gate = Gate(ABI.load(), users, journal, mode="enforce")
    human = users.credential(users.login(nurse)[0])
    rt = Runtime(users, gate, journal, procs, pinned_detector, page_active_h=page_active_h, n_beds=n_beds)
    return rt, human
