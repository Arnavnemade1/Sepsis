"""Two clinical analyses of the saved YAIB MIMIC-IV sepsis predictions: subgroups and alerts before treatment.

Registered in ``artifacts/yaib/miiv_clinical_prereg.json`` before it ran. Nothing is refitted: it
reads the 25 test runs already saved for our model (``ours_r*_f*.parquet``) and for YAIB's GRU
(``pred_indicators.csv.gz``), pairs them with ``bench._join`` (refused unless the rows and labels
agree), and joins three things from the MIMIC-IV lake:

* race (``hosp/admissions``), collapsed into the registered groups; age and sex from YAIB's
  cohort (``sta.parquet``);
* the first antibiotic of each stay, relative to ICU admission: ICU antibiotic administrations
  (``icu/inputevents``, order categories 08 and 09) and antibiotic prescriptions in the same
  hospital admission (``hosp/prescriptions``, registered drug list, no eye, ear or skin routes);
* ICU admission time (``icu/icustays``).

Statistics are those of ``yaib_paired_fast``: each run's AUROC, averaged over the 25 runs; stays
resampled within each repetition (YAIB's five folds of a repetition share one test set), 1,000
draws from one ``default_rng(0)``. Each run's alarm threshold is set so that 15% of its
never-septic test stays alarm at least once, the alarm budget the ICU detector is compared
under. Only aggregates are written; any count below 11 is suppressed.

python -m backend.ml.scripts.yaib_miiv_clinical --ours <dir> --gru <log dir> --lake <mimic lake> \
    --cohort <yaib cohort dir> --out <json>
"""
from __future__ import annotations

import json
import re
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from backend.ml.scripts.yaib_paired_fast import _Sorted, load_runs
from backend.ml.yaib.bench import _join

BUDGET = 0.15          # share of never-septic test stays a run's threshold lets alarm
MIN_CELL = 11          # counts below this are suppressed, and a group with fewer septic stays gets no metrics
ABX_CATEGORIES = ("08-Antibiotics (IV)", "09-Antibiotics (Non IV)")
ABX_DRUGS = re.compile(
    r"amikacin|amoxicillin|ampicillin|azithromycin|aztreonam|cefazolin|cefepime|cefiderocol|cefotaxime|"
    r"cefotetan|cefoxitin|cefpodoxime|ceftaroline|ceftazidime|ceftolozane|ceftriaxone|cefuroxime|cephalexin|"
    r"ciprofloxacin|clarithromycin|clindamycin|colistin|dalbavancin|daptomycin|doxycycline|ertapenem|"
    r"erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|"
    r"moxifloxacin|nafcillin|nitrofurantoin|oxacillin|penicillin|piperacillin|polymyxin|rifampin|"
    r"sulfamethoxazole|tedizolid|tigecycline|tobramycin|vancomycin", re.I)
NON_SYSTEMIC_ROUTES = {"OU", "OS", "OD", "AU", "AS", "AD", "TP", "EX", "OPTH", "OPHTH", "OTIC", "TOPICAL", "VG",
                       "VAGINAL", "IH", "NEB", "INHALATION", "BUCCAL", "MUCOUS MEMBRANE"}
RACE_GROUPS = (("White", r"^WHITE|^PORTUGUESE"), ("Black", r"^BLACK"),
               ("Hispanic or Latino", r"^HISPANIC|^SOUTH AMERICAN"), ("Asian", r"^ASIAN"),
               ("Unknown or declined", r"^UNKNOWN|^UNABLE|^PATIENT DECLINED"))
AGE_BANDS = ((18, 45, "18-44"), (45, 65, "45-64"), (65, 80, "65-79"), (80, 200, "80+"))


def race_group(race: str) -> str:
    for name, pat in RACE_GROUPS:
        if re.match(pat, str(race or "").upper()):
            return name
    return "Other or multiple"


def age_band(age: float) -> Optional[str]:
    for lo, hi, name in AGE_BANDS:
        if lo <= age < hi:
            return name
    return None


def first_antibiotic(lake: str, stays: pd.DataFrame) -> pd.Series:
    """Hours from ICU admission to the first antibiotic, per stay (NaN: none recorded)."""
    import pyarrow.dataset as ds

    ie = ds.dataset(f"{lake}/icu/inputevents", format="parquet").to_table(
        columns=["stay_id", "starttime", "ordercategoryname"]).to_pandas()
    ie = ie[ie["ordercategoryname"].isin(ABX_CATEGORIES) & ie["stay_id"].isin(stays.index)]
    icu = ie.groupby("stay_id")["starttime"].min()
    rx = ds.dataset(f"{lake}/hosp/prescriptions", format="parquet").to_table(
        columns=["hadm_id", "starttime", "drug", "route"]).to_pandas()
    rx = rx[rx["hadm_id"].isin(stays["hadm_id"]) & rx["drug"].astype(str).str.contains(ABX_DRUGS)
            & ~rx["route"].astype(str).str.upper().str.strip().isin(NON_SYSTEMIC_ROUTES)]
    hosp = rx.groupby("hadm_id")["starttime"].min()
    t = pd.concat([icu.rename("icu"), stays["hadm_id"].map(hosp).rename("hosp")], axis=1).min(axis=1)
    return (pd.to_datetime(t) - pd.to_datetime(stays["intime"])).dt.total_seconds() / 3600.0


def stay_table(lake: str, cohort: str) -> pd.DataFrame:
    import pyarrow.dataset as ds

    sta = pd.read_parquet(f"{cohort}/sta.parquet").set_index("stay_id")
    icu = ds.dataset(f"{lake}/icu/icustays", format="parquet").to_table(
        columns=["stay_id", "hadm_id", "intime"]).to_pandas().set_index("stay_id")
    adm = ds.dataset(f"{lake}/hosp/admissions", format="parquet").to_table(
        columns=["hadm_id", "race"]).to_pandas().drop_duplicates("hadm_id").set_index("hadm_id")
    t = icu.loc[icu.index.intersection(sta.index)].copy()
    t["race"] = t["hadm_id"].map(adm["race"]).map(race_group)
    t["sex"] = sta["sex"].reindex(t.index)
    t["age"] = sta["age"].reindex(t.index).map(lambda a: age_band(a) if pd.notna(a) else None)
    t["abx_h"] = first_antibiotic(lake, t)
    return t


class _Run:
    """One run's paired rows, and per-stay alarms at each model's own 15% budget."""

    def __init__(self, f: pd.DataFrame, stays: np.ndarray, abx_h: np.ndarray):
        self.f = f
        self.c = np.searchsorted(stays, f["stay_id"].to_numpy())
        y = f["label_ours"].to_numpy() > 0
        n = len(stays)
        self.septic = np.zeros(n, bool)
        np.logical_or.at(self.septic, self.c, y)
        end = f["hour"].to_numpy() + 1.0                     # a row's prediction is made at its hour's end
        self.pre = ~(end > abx_h[self.c])                    # NaN (no antibiotic) keeps every row
        self.alarm, self.alarm_pre = {}, {}
        for m in ("p_ours", "p_base"):
            p = f[m].to_numpy()
            top = np.full(n, -np.inf)
            np.maximum.at(top, self.c, p)
            t = np.quantile(top[~self.septic], 1 - BUDGET)
            self.alarm[m] = top > t
            hit = np.zeros(n, bool)
            np.logical_or.at(hit, self.c[(p > t) & self.pre], True)
            self.alarm_pre[m] = hit

    def sorted_for(self, rows: np.ndarray) -> Dict[str, Optional[_Sorted]]:
        y = self.f["label_ours"].to_numpy()[rows]
        if y.min() == y.max():
            return {"p_ours": None, "p_base": None}
        return {m: _Sorted(y, self.f[m].to_numpy()[rows], self.c[rows]) for m in ("p_ours", "p_base")}


def _metrics(run: _Run, srt: dict, in_group: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    out = {}
    for m, tag in (("p_ours", "ours"), ("p_base", "gru")):
        out[f"auroc_{tag}"] = srt[m].auc(w) if srt[m] is not None else np.nan
        neg, pos = in_group & ~run.septic, in_group & run.septic
        wn, wp = (w * neg).sum(), (w * pos).sum()
        out[f"false_alarm_{tag}"] = (w * neg * run.alarm[m]).sum() / wn if wn else np.nan
        out[f"sensitivity_{tag}"] = (w * pos * run.alarm[m]).sum() / wp if wp else np.nan
        out[f"caught_before_abx_{tag}"] = (w * pos * run.alarm_pre[m]).sum() / wp if wp else np.nan
    out["auroc_delta"] = out["auroc_ours"] - out["auroc_gru"]
    return out


def analyse(ours: dict, gru: dict, stays_t: pd.DataFrame, n_boot: int = 1000, seed: int = 0,
            say=lambda s: None) -> dict:
    keys = sorted(ours)
    if set(keys) != set(gru):
        raise ValueError("runs differ between our model and the GRU")
    by_rep: Dict[int, List[pd.DataFrame]] = {}
    for k in keys:
        by_rep.setdefault(k[0], []).append(_join(ours[k], gru[k]))
    cuts = {"all": None, "race": "race", "sex": "sex", "age": "age"}
    rng = np.random.default_rng(seed)
    point: Dict[tuple, List[dict]] = {}
    draws: Dict[tuple, List[np.ndarray]] = {}
    counts: Dict[tuple, Dict[str, set]] = {}
    t0 = time.time()
    for r, frames in sorted(by_rep.items()):
        stays = np.unique(frames[0]["stay_id"].to_numpy())
        missing = np.setdiff1d(stays, stays_t.index.to_numpy())
        if len(missing):
            raise ValueError(f"repetition {r}: {len(missing)} test stays have no ICU or cohort record")
        st = stays_t.loc[stays]
        runs = [_Run(f, stays, st["abx_h"].to_numpy(dtype=float)) for f in frames]
        cells = []  # (key, run index, rows mask, stay mask)
        for scope in ("all hours", "before antibiotics"):
            for cut, col in cuts.items():
                if scope == "before antibiotics" and cut != "all":
                    continue
                values = ["all"] if col is None else sorted(v for v in st[col].dropna().unique())
                for v in values:
                    in_group = np.ones(len(stays), bool) if col is None else (st[col] == v).to_numpy()
                    key = (scope, cut, v)
                    cnt = counts.setdefault(key, {"stays": set(), "septic": set()})
                    for i, run in enumerate(runs):
                        rows = in_group[run.c] & (run.pre if scope == "before antibiotics" else True)
                        cnt["stays"].update(stays[in_group].tolist())
                        cnt["septic"].update(stays[in_group & run.septic].tolist())
                        cells.append((key, i, in_group, run.sorted_for(np.flatnonzero(rows))))
        ones = np.ones(len(stays))
        for key, i, g, srt in cells:
            point.setdefault(key, []).append(_metrics(runs[i], srt, g, ones))
        acc = {key: np.zeros((n_boot, 9)) for key in {c[0] for c in cells}}
        nrun = {key: 0 for key in acc}
        for key, *_ in cells:
            nrun[key] += 1
        for b in range(n_boot):
            w = np.bincount(rng.integers(0, len(stays), len(stays)), minlength=len(stays)).astype(float)
            for key, i, g, srt in cells:
                acc[key][b] += np.array(list(_metrics(runs[i], srt, g, w).values())) / nrun[key]
        for key, a in acc.items():
            draws.setdefault(key, []).append(a)
        say(f"repetition {r}: {len(frames)} runs, {len(cells)} cells x {n_boot} draws, {time.time() - t0:.0f}s")
    names = ["auroc_ours", "false_alarm_ours", "sensitivity_ours", "caught_before_abx_ours", "auroc_gru",
             "false_alarm_gru", "sensitivity_gru", "caught_before_abx_gru", "auroc_delta"]
    out = {"schema": "yaib_miiv_clinical/1", "budget": BUDGET, "runs": len(keys), "repetitions": len(by_rep),
           "n_boot": n_boot, "cells": []}
    groups_per_cut = {}
    for (scope, cut, v) in point:
        groups_per_cut.setdefault((scope, cut), set()).add(v)
    stacked = {key: np.nanmean(np.stack(d), axis=0) for key, d in draws.items()}  # mean over repetitions
    for key in sorted(point):
        scope, cut, v = key
        septic = len(counts[key]["septic"])
        cell = {"scope": scope, "cut": cut, "group": v,
                "stays": len(counts[key]["stays"]) if len(counts[key]["stays"]) >= MIN_CELL else None,
                "septic_stays": septic if septic >= MIN_CELL else None}
        if septic >= MIN_CELL:
            pt = pd.DataFrame(point[key]).mean().to_dict()
            col = {n: i for i, n in enumerate(["auroc_ours", "false_alarm_ours", "sensitivity_ours",
                                                "caught_before_abx_ours", "auroc_gru", "false_alarm_gru",
                                                "sensitivity_gru", "caught_before_abx_gru", "auroc_delta"])}
            for n in names:
                lo, hi = np.nanpercentile(stacked[key][:, col[n]], [2.5, 97.5])
                cell[n] = {"value": pt[n], "ci95": [float(lo), float(hi)]}
            k = len(groups_per_cut[(scope, cut)]) - 1
            if cut != "all" and k > 0:
                ref = max(groups_per_cut[(scope, cut)], key=lambda g: len(counts[(scope, cut, g)]["stays"]))
                cell["reference"] = ref
                if v != ref:
                    a = 0.05 / k  # Bonferroni over the comparisons in this cut
                    for n in ("auroc_ours", "false_alarm_ours", "sensitivity_ours"):
                        d = stacked[key][:, col[n]] - stacked[(scope, cut, ref)][:, col[n]]
                        lo, hi = np.nanpercentile(d, [100 * a / 2, 100 * (1 - a / 2)])
                        pr = pd.DataFrame(point[(scope, cut, ref)]).mean().to_dict()
                        cell[f"{n}_minus_reference"] = {"value": pt[n] - pr[n], "ci_bonferroni": [float(lo), float(hi)],
                                                        "flagged": bool(lo > 0 or hi < 0)}
        out["cells"].append(cell)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    from backend.ml.jsonio import json_safe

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
    say(f"loaded {len(ours)} of our runs, {len(gru)} GRU runs")
    res = analyse(ours, gru, stays_t, a.n_boot, say=say)
    res["stays_with_antibiotic_share"] = float(stays_t["abx_h"].notna().mean())
    res["antibiotic_before_icu_share"] = float((stays_t["abx_h"] <= 0).mean())
    with open(a.out, "w") as fh:
        json.dump(json_safe(res), fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
