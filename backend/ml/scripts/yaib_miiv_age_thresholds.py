"""Age-aware alarm lines for the saved YAIB MIMIC-IV sepsis predictions, cross-fitted on test stays.

Registered in ``artifacts/yaib/miiv_age_prereg.json`` before it ran. The subgroup analysis
(``yaib_miiv_clinical``) found that one shared alarm line gives patients 65 and over more false
alarms, and patients 80 and over lower sensitivity. This script asks whether a line per age band
closes those gaps, and what it costs the other bands. Nothing is refitted.

Each stay falls in one of two halves by a hash of its stay id. A run's lines are fitted on one
half of its test stays and applied to the other, in both directions, so no stay is scored by a line
it helped set. Three rules:

* ``global``: one line letting 15% of never-septic stays alarm (the published rule, cross-fitted);
* ``equal_false_alarms``: a line per age band letting 15% of that band's never-septic stays alarm;
* ``equal_sensitivity``: a line per age band whose sensitivity matches the global rule's overall one.

Statistics follow ``yaib_miiv_clinical``: metrics averaged over the 25 runs, test stays resampled
within each repetition, 1,000 draws from one ``default_rng(0)``. The lines are refitted inside every
draw. Only aggregates are written; any count below 11 is suppressed.

python -m backend.ml.scripts.yaib_miiv_age_thresholds --ours <dir> --gru <log dir> --lake <mimic lake> \
    --cohort <yaib cohort dir> --out <json>
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from backend.ml.scripts.yaib_miiv_clinical import AGE_BANDS, BUDGET, MIN_CELL

RULES = ("global", "equal_false_alarms", "equal_sensitivity")
BANDS = tuple(name for _, _, name in AGE_BANDS)
METRICS = ("false_alarm", "sensitivity", "caught_before_abx", "alarm_rate")
GAP_METRICS = ("false_alarm", "sensitivity", "caught_before_abx")
MIN_FIT_NEG = 100      # never-septic stays a band needs in a fitting half for its own false-alarm line
MIN_FIT_POS = 20       # septic stays a band needs in a fitting half for its own sensitivity line
FA_GAP_MAX = 0.01      # criterion B1
FA_TOTAL_TOL = 0.005   # criterion B2
SENS_GAP_MAX = 0.02    # criterion C1


def half_of(stay_ids: Sequence) -> np.ndarray:
    """The registered split: sha256 of the stay id as a decimal string, modulo 2."""
    return np.array([int(hashlib.sha256(str(int(s)).encode()).hexdigest(), 16) % 2 for s in stay_ids],
                    dtype=np.int8)


def wthreshold(scores_sorted: np.ndarray, w: np.ndarray, share: float) -> float:
    """Smallest score t with the weighted share of scores above t at most ``share``."""
    c = np.cumsum(w)
    if len(c) == 0 or c[-1] <= 0:
        return np.inf
    i = int(np.searchsorted(c, (1.0 - share) * c[-1], side="left"))
    return float(scores_sorted[min(i, len(scores_sorted) - 1)])


def stay_scores(f: pd.DataFrame, stays: np.ndarray, abx_h: np.ndarray):
    """Per stay: septic, highest score over all hours, and highest over hours ending by the first antibiotic."""
    c = np.searchsorted(stays, f["stay_id"].to_numpy())
    p = f["p_ours"].to_numpy(dtype=float)
    n = len(stays)
    septic = np.zeros(n, bool)
    np.logical_or.at(septic, c, f["label_ours"].to_numpy() > 0)
    top = np.full(n, -np.inf)
    np.maximum.at(top, c, p)
    pre = ~((f["hour"].to_numpy() + 1.0) > abx_h[c])      # NaN (no antibiotic) keeps every row
    top_pre = np.full(n, -np.inf)
    np.maximum.at(top_pre, c[pre], p[pre])
    return septic, top, top_pre


class RunLines:
    """One run's stays, sorted per fitting half, band and outcome, ready to fit lines under any weights."""

    def __init__(self, septic: np.ndarray, top: np.ndarray, top_pre: np.ndarray, band: np.ndarray,
                 half: np.ndarray, n_bands: int):
        self.septic, self.top, self.top_pre, self.band, self.half = septic, top, top_pre, band, half
        self.nb = n_bands
        self.groups = {}
        for h in (0, 1):
            fit = half == h
            for kind, out in (("neg", ~septic), ("pos", septic)):
                self.groups[(kind, h, -1)] = self._sorted(fit & out)
                for b in range(n_bands):
                    self.groups[(kind, h, b)] = self._sorted(fit & out & (band == b))
        self.scored_by = 1 - half                       # the half whose lines score each stay
        self.band0 = np.where(band >= 0, band, 0)

    def _sorted(self, mask: np.ndarray):
        idx = np.flatnonzero(mask)
        o = np.argsort(self.top[idx], kind="stable")
        return idx[o], self.top[idx][o]

    def lines(self, w: np.ndarray):
        """Lines[rule, fitting half, band] under stay weights ``w``, and how many fell back to the global line."""
        t = np.empty((len(RULES), 2, self.nb))
        fallbacks = 0
        for h in (0, 1):
            idx, s = self.groups[("neg", h, -1)]
            tg = wthreshold(s, w[idx], BUDGET)
            pidx, ps = self.groups[("pos", h, -1)]
            wp = w[pidx]
            sens = float((wp * (ps > tg)).sum() / wp.sum()) if wp.sum() > 0 else np.nan
            t[0, h, :] = tg
            for b in range(self.nb):
                idx, s = self.groups[("neg", h, b)]
                if len(idx) >= MIN_FIT_NEG:
                    t[1, h, b] = wthreshold(s, w[idx], BUDGET)
                else:
                    t[1, h, b], fallbacks = tg, fallbacks + 1
                idx, s = self.groups[("pos", h, b)]
                if len(idx) >= MIN_FIT_POS and np.isfinite(sens):
                    t[2, h, b] = wthreshold(s, w[idx], sens)
                else:
                    t[2, h, b], fallbacks = tg, fallbacks + 1
        return t, fallbacks

    def score(self, t: np.ndarray, w: np.ndarray, masks: List[np.ndarray]) -> np.ndarray:
        """Metrics[rule, group, metric] for the stays in each mask, each stay scored by the other half's lines."""
        out = np.full((len(RULES), len(masks), len(METRICS)), np.nan)
        for r in range(len(RULES)):
            thr = t[r, self.scored_by, self.band0]
            thr = np.where(self.band >= 0, thr, t[0, self.scored_by, 0])   # no band: the global line
            alarm, alarm_pre = self.top > thr, self.top_pre > thr
            for g, m in enumerate(masks):
                wn, wp, wa = w * (m & ~self.septic), w * (m & self.septic), w * m
                sn, sp, sa = wn.sum(), wp.sum(), wa.sum()
                out[r, g, 0] = (wn * alarm).sum() / sn if sn else np.nan
                out[r, g, 1] = (wp * alarm).sum() / sp if sp else np.nan
                out[r, g, 2] = (wp * alarm_pre).sum() / sp if sp else np.nan
                out[r, g, 3] = (wa * alarm).sum() / sa if sa else np.nan
        return out


def analyse(by_rep: Dict[int, List[pd.DataFrame]], stays_t: pd.DataFrame, n_boot: int = 1000, seed: int = 0,
            say=lambda s: None) -> dict:
    """``by_rep``: each repetition's runs as ``bench._join`` frames; ``stays_t``: age band and abx_h per stay."""
    bands = list(BANDS)
    G = 1 + len(bands)
    rng = np.random.default_rng(seed)
    point, draws = [], []
    counts = [{"stays": set(), "septic": set()} for _ in range(G)]
    fallbacks, t0 = 0, time.time()
    for r, frames in sorted(by_rep.items()):
        stays = np.unique(frames[0]["stay_id"].to_numpy())
        for f in frames[1:]:
            if not np.array_equal(np.unique(f["stay_id"].to_numpy()), stays):
                raise ValueError(f"repetition {r}: runs do not share one test set")
        missing = np.setdiff1d(stays, stays_t.index.to_numpy())
        if len(missing):
            raise ValueError(f"repetition {r}: {len(missing)} test stays have no ICU or cohort record")
        st = stays_t.loc[stays]
        band = st["age"].map({b: i for i, b in enumerate(bands)}).fillna(-1).astype(int).to_numpy()
        half = half_of(stays)
        abx = st["abx_h"].to_numpy(dtype=float)
        masks = [np.ones(len(stays), bool)] + [band == i for i in range(len(bands))]
        runs = []
        for f in frames:
            septic, top, top_pre = stay_scores(f, stays, abx)
            runs.append(RunLines(septic, top, top_pre, band, half, len(bands)))
            for g, m in enumerate(masks):
                counts[g]["stays"].update(stays[m].tolist())
                counts[g]["septic"].update(stays[m & septic].tolist())
        ones = np.ones(len(stays))
        for run in runs:
            t, fb = run.lines(ones)
            fallbacks += fb
            point.append(run.score(t, ones, masks))
        acc = np.zeros((n_boot, len(RULES), G, len(METRICS)))
        for b in range(n_boot):
            w = np.bincount(rng.integers(0, len(stays), len(stays)), minlength=len(stays)).astype(float)
            for run in runs:
                acc[b] += run.score(run.lines(w)[0], w, masks) / len(runs)
        draws.append(acc)
        say(f"repetition {r}: {len(frames)} runs x {n_boot} draws, {time.time() - t0:.0f}s")
    pt = np.nanmean(np.stack(point), axis=0)              # mean over the runs
    dr = np.nanmean(np.stack(draws), axis=0)              # mean over repetitions, per draw
    names = ["all"] + bands
    ok = [len(counts[g]["septic"]) >= MIN_CELL for g in range(G)]
    ref = max(range(1, G), key=lambda g: len(counts[g]["stays"]))
    k = sum(ok[1:]) - 1
    out = {"schema": "yaib_miiv_age_thresholds/1", "budget": BUDGET, "runs": len(point),
           "repetitions": len(by_rep), "n_boot": n_boot, "reference": names[ref],
           "fallbacks": fallbacks, "cells": []}
    pct = lambda d, q: [float(x) for x in np.nanpercentile(d, q)]  # noqa: E731
    for ri, rule in enumerate(RULES):
        for g, name in enumerate(names):
            ns, nsep = len(counts[g]["stays"]), len(counts[g]["septic"])
            cell = {"rule": rule, "group": name, "stays": ns if ns >= MIN_CELL else None,
                    "septic_stays": nsep if nsep >= MIN_CELL else None}
            if ok[g]:
                for mi, m in enumerate(METRICS):
                    cell[m] = {"value": float(pt[ri, g, mi]), "ci95": pct(dr[:, ri, g, mi], [2.5, 97.5])}
                    if ri > 0:
                        lo, hi = pct(dr[:, ri, g, mi] - dr[:, 0, g, mi], [2.5, 97.5])
                        cell[f"{m}_minus_global"] = {"value": float(pt[ri, g, mi] - pt[0, g, mi]),
                                                     "ci95": [lo, hi], "flagged": bool(lo > 0 or hi < 0)}
                if g > 0:
                    cell["reference"] = names[ref]
                if g > 0 and g != ref and ok[ref] and k > 0:
                    a = 0.05 / k                       # Bonferroni over the bands compared
                    for m in GAP_METRICS:
                        mi = METRICS.index(m)
                        lo, hi = pct(dr[:, ri, g, mi] - dr[:, ri, ref, mi], [100 * a / 2, 100 * (1 - a / 2)])
                        cell[f"{m}_minus_reference"] = {"value": float(pt[ri, g, mi] - pt[ri, ref, mi]),
                                                        "ci_bonferroni": [lo, hi], "flagged": bool(lo > 0 or hi < 0)}
            out["cells"].append(cell)
    out["criteria"] = criteria(out)
    return out


def criteria(out: dict) -> dict:
    """The registered criteria B1, B2 and C1, each with the numbers it was decided on."""
    cell = {(c["rule"], c["group"]): c for c in out["cells"]}

    def gap(rule, group, m, limit):
        d = cell.get((rule, group), {}).get(f"{m}_minus_reference")
        if d is None:
            return {"group": group, "passed": False, "why": "no comparison (suppressed or the reference band)"}
        return {"group": group, "value": d["value"], "ci_bonferroni": d["ci_bonferroni"],
                "passed": bool(abs(d["value"]) <= limit and not d["flagged"])}

    b1 = [gap("equal_false_alarms", g, "false_alarm", FA_GAP_MAX) for g in ("65-79", "80+")]
    fa = cell.get(("equal_false_alarms", "all"), {}).get("false_alarm")
    b2 = {"value": fa["value"] if fa else None,
          "passed": bool(fa is not None and abs(fa["value"] - BUDGET) <= FA_TOTAL_TOL)}
    c1 = gap("equal_sensitivity", "80+", "sensitivity", SENS_GAP_MAX)
    return {"B1": {"bands": b1, "passed": all(x["passed"] for x in b1)}, "B2": b2, "C1": c1}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    from backend.ml.jsonio import json_safe
    from backend.ml.scripts.yaib_miiv_clinical import stay_table
    from backend.ml.scripts.yaib_paired_fast import load_runs
    from backend.ml.yaib.bench import _join

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ours", required=True)
    ap.add_argument("--gru", required=True)
    ap.add_argument("--lake", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    say = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    stays_t = stay_table(a.lake, a.cohort)
    say(f"{len(stays_t)} stays; first antibiotic found for {int(stays_t['abx_h'].notna().sum())}")
    ours, gru = load_runs(a.ours, a.gru)
    if set(ours) != set(gru):
        raise ValueError("runs differ between our model and the GRU")
    by_rep: Dict[int, List[pd.DataFrame]] = {}
    for key in sorted(ours):
        by_rep.setdefault(key[0], []).append(_join(ours[key], gru[key]))
    say(f"loaded {len(ours)} runs in {len(by_rep)} repetitions")
    res = analyse(by_rep, stays_t, a.n_boot, say=say)
    with open(a.out, "w") as fh:
        json.dump(json_safe(res), fh, indent=1)
    say(f"criteria: {json.dumps({k: v['passed'] for k, v in res['criteria'].items()})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
