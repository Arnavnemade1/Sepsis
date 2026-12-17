"""Screen an older-patient specialist on YAIB MIMIC-IV's development runs, validation only.

Registered in ``artifacts/yaib/miiv_age_specialist_prereg.json`` before any fit. The general model
is the configuration MIMIC-IV's 25 runs used; the specialist is the same configuration fitted and
early-stopped on stays aged 65 or over only (``bench run --train-min-age``). For stays aged 65 or
over the blend is the mean of the two scores; younger stays keep the general score. The screen
compares the blend with the general model on validation AUROC, overall and within each age band,
and applies the registered criteria. No test row is read.

    python -m backend.ml.scripts.yaib_miiv_age_specialist commands --selection <selection.json> ...
    python -m backend.ml.scripts.yaib_miiv_age_specialist screen --general <dir> --specialist <dir> \
        --cohort <dir with sta.parquet> --out <json>
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backend.ml.scripts.yaib_miiv_clinical import AGE_BANDS, MIN_CELL, age_band

MIN_AGE = 65.0
WEIGHT = 0.5             # the general model's share of an older stay's blended score
RUNS = "0:0,0:1"
S1_MIN, S2_MIN, S3_MIN = 0.003, 0.0, -0.0005


def commands(selection: dict, cohort: str, store: str, work: str, threads: int = 2) -> Dict[str, List[str]]:
    """The general and specialist development fits: the selection's own command, pointed at fresh
    checkpoints and output, limited to the development runs, with validation predictions saved."""
    from backend.ml.scripts import yaib_final as F
    out = {}
    for name in ("general", "specialist"):
        d = os.path.join(work, name)
        base = F.build(selection, cohort, os.path.join(d, "ckpt"), store, os.path.join(d, "test"),
                       os.path.join(d, "fit.json"), threads)
        extra = ["--runs", RUNS, "--validation-only", "--save-validation", os.path.join(d, "val"),
                 "--resume-dir", os.path.join(d, "ckpt"), "--predictions", os.path.join(d, "test"),
                 "--out", os.path.join(d, "fit.json")]
        if name == "specialist":
            extra += ["--train-min-age", str(MIN_AGE)]
        out[name] = base + extra
    return out


def _runs(directory: str) -> Dict[Tuple[int, int], pd.DataFrame]:
    out = {}
    for path in sorted(glob.glob(os.path.join(directory, "val_r*_f*.parquet"))):
        r, f = (int(v) for v in re.search(r"val_r(\d+)_f(\d+)\.parquet$", path).groups())
        out[(r, f)] = pd.read_parquet(path)
    return out


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def screen(general: Dict[tuple, pd.DataFrame], specialist: Dict[tuple, pd.DataFrame], age: pd.Series,
           min_age: float = MIN_AGE, weight: float = WEIGHT) -> dict:
    if set(general) != set(specialist) or not general:
        raise ValueError(f"runs differ: general {sorted(general)}, specialist {sorted(specialist)}")
    bands = [name for _, _, name in AGE_BANDS]
    per_run, counts = [], {b: {"stays": set(), "septic": set()} for b in ["all"] + bands}
    for key in sorted(general):
        g = general[key]
        s = specialist[key][["stay_id", "hour", "p"]].rename(columns={"p": "p_spec"})
        m = g.merge(s, on=["stay_id", "hour"], how="left")
        a = age.reindex(m["stay_id"]).to_numpy(dtype=float)
        old = a >= min_age
        if np.isnan(m.loc[old, "p_spec"].to_numpy()).any():
            raise ValueError(f"run {key}: an older validation row has no specialist score")
        if (~old & m["p_spec"].notna().to_numpy()).any():
            raise ValueError(f"run {key}: the specialist scored a younger stay's validation row")
        p_blend = np.where(old, weight * m["p"].to_numpy() + (1 - weight) * m["p_spec"].to_numpy(), m["p"].to_numpy())
        y = m["label"].to_numpy(dtype=float)
        band = np.array([age_band(x) if np.isfinite(x) else None for x in a], dtype=object)
        row = {"run": f"{key[0]}:{key[1]}"}
        for name in ["all"] + bands:
            sel = np.ones(len(m), bool) if name == "all" else (band == name)
            sid = m["stay_id"].to_numpy()[sel]
            counts[name]["stays"].update(sid.tolist())
            counts[name]["septic"].update(sid[y[sel] > 0].tolist())
            ag, ab = _auc(y[sel], m["p"].to_numpy()[sel]), _auc(y[sel], p_blend[sel])
            cell = {"general": ag, "blend": ab, "delta": ab - ag}
            if name in ("65-79", "80+"):
                cell["specialist"] = _auc(y[sel], m["p_spec"].to_numpy()[sel])
            row[name] = cell
        per_run.append(row)
    out = {"schema": "yaib_miiv_age_specialist/1", "min_age": min_age, "weight": weight,
           "runs": [r["run"] for r in per_run], "per_run": per_run, "bands": {}}
    for name in ["all"] + bands:
        ns, nsep = len(counts[name]["stays"]), len(counts[name]["septic"])
        cell = {"stays": ns if ns >= MIN_CELL else None, "septic_stays": nsep if nsep >= MIN_CELL else None}
        if nsep >= MIN_CELL:
            for k in ("general", "blend", "delta", "specialist"):
                vals = [r[name][k] for r in per_run if k in r[name]]
                if vals:
                    cell[k] = float(np.mean(vals))
        out["bands"][name] = cell
    d80 = [r["80+"]["delta"] for r in per_run]
    out["criteria"] = {
        "S1": {"mean": float(np.mean(d80)), "per_run": d80,
               "passed": bool(np.mean(d80) >= S1_MIN and min(d80) > 0)},
        "S2": {"mean": out["bands"]["65-79"].get("delta"),
               "passed": bool(out["bands"]["65-79"].get("delta", -1) >= S2_MIN)},
        "S3": {"mean": out["bands"]["all"].get("delta"),
               "passed": bool(out["bands"]["all"].get("delta", -1) >= S3_MIN)},
    }
    out["proceed_to_test"] = all(c["passed"] for c in out["criteria"].values())
    for r in out["per_run"]:          # per-run cells keep only AUROCs: no counts below the floor leak
        for name in ["all"] + bands:
            if out["bands"][name].get("septic_stays") is None:
                r[name] = None
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("commands", help="print the two development fits as JSON")
    c.add_argument("--selection", required=True)
    c.add_argument("--cohort", required=True)
    c.add_argument("--feature-store", required=True)
    c.add_argument("--work", required=True)
    c.add_argument("--threads", type=int, default=2)
    s = sub.add_parser("screen")
    s.add_argument("--general", required=True)
    s.add_argument("--specialist", required=True)
    s.add_argument("--cohort", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "commands":
        with open(a.selection) as fh:
            sel = json.load(fh)
        print(json.dumps(commands(sel, a.cohort, a.feature_store, a.work, a.threads)))
        return 0
    age = pd.read_parquet(os.path.join(a.cohort, "sta.parquet")).set_index("stay_id")["age"]
    res = screen(_runs(a.general), _runs(a.specialist), age)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v["passed"] for k, v in res["criteria"].items()}), "proceed:", res["proceed_to_test"],
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
