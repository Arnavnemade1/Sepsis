"""Checks ``yaib_miiv_clinical`` on synthetic runs where every answer is known.

python -m backend.ml.scripts.verify_yaib_miiv_clinical
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from backend.ml.scripts import yaib_miiv_clinical as C
from backend.ml.scripts import yaib_paired_fast as F
from backend.ml.yaib.bench import _join


def _world(seed: int = 7):
    rng = np.random.default_rng(seed)
    n, hours = 600, 12
    stay_ids = np.arange(1000, 1000 + n)
    t = pd.DataFrame(index=pd.Index(stay_ids, name="stay_id"))
    t["race"] = np.where(np.arange(n) < 380, "White", np.where(np.arange(n) < 560, "Black", "Asian"))
    t["sex"] = np.where(np.arange(n) % 2 == 0, "Male", "Female")
    t["age"] = np.where(np.arange(n) % 3 == 0, "80+", "45-64")
    septic = rng.random(n) < 0.25
    septic[560:] = False
    septic[560:565] = True                    # Asian: 5 septic stays, below the reporting floor
    t["abx_h"] = np.where(rng.random(n) < 0.6, rng.uniform(2, 10, n), np.nan)
    ours, gru = {}, {}
    for rep in range(2):
        test = np.sort(rng.choice(n, 300, replace=False))
        for fold in range(2):
            rows = []
            for i in test:
                for h in range(hours):
                    y = float(septic[i] and h >= 6)
                    noisy = 2.5 if t["race"].iloc[i] == "Black" else 1.0   # planted: Black stays scored worse
                    po = 1 / (1 + np.exp(-(2.0 * y + noisy * rng.normal())))
                    pg = 1 / (1 + np.exp(-(1.0 * y + noisy * rng.normal())))
                    rows.append((stay_ids[i], float(h), y, po, pg))
            a = pd.DataFrame(rows, columns=["stay_id", "hour", "label", "po", "pg"])
            ours[(rep, fold)] = a[["stay_id", "hour", "label"]].assign(p=a["po"])
            gru[(rep, fold)] = a[["stay_id", "hour", "label"]].assign(hour=a["hour"] * 3.6e6, p=a["pg"])
    return ours, gru, t


def main() -> int:
    ours, gru, t = _world()
    res = C.analyse(ours, gru, t, n_boot=200)
    cells = {(c["scope"], c["cut"], c["group"]): c for c in res["cells"]}
    fails = []

    def check(name, ok):
        print(f"{'PASS' if ok else 'FAIL'} {name}")
        if not ok:
            fails.append(name)

    a = cells[("all hours", "all", "all")]
    want = np.mean([roc_auc_score(ours[k]["label"], ours[k]["p"]) for k in sorted(ours)])
    check("AUROC is the mean of the runs' AUROCs", abs(a["auroc_ours"]["value"] - want) < 1e-12)
    d = F.compare(ours, gru, n_boot=50)["auroc_delta"]
    check("the paired difference equals yaib_paired_fast's", abs(a["auroc_delta"]["value"] - d) < 1e-12)
    check("the false-alarm rate sits at the 15% budget", abs(a["false_alarm_ours"]["value"] - 0.15) < 0.02)
    pre = []
    for k in sorted(ours):
        f = _join(ours[k], gru[k])
        keep = ~((f["hour"] + 1.0).to_numpy() > t.loc[f["stay_id"], "abx_h"].to_numpy())
        pre.append(roc_auc_score(f["label_ours"][keep], f["p_ours"][keep]))
    b = cells[("before antibiotics", "all", "all")]
    check("before-antibiotics AUROC uses only rows ending at or before the first antibiotic",
          abs(b["auroc_ours"]["value"] - np.mean(pre)) < 1e-12)
    asian = cells[("all hours", "race", "Asian")]
    check("a group under 11 septic stays gets no metrics", asian["septic_stays"] is None and "auroc_ours" not in asian)
    black = cells[("all hours", "race", "Black")]
    check("the reference is the largest group", black.get("reference") == "White")
    check("a planted AUROC gap is flagged", black["auroc_ours_minus_reference"]["flagged"]
          and black["auroc_ours_minus_reference"]["value"] < 0)
    sexf = cells[("all hours", "sex", "Female")]
    check("no gap is flagged where none was planted", not sexf["auroc_ours_minus_reference"]["flagged"])
    lo, hi = a["auroc_delta"]["ci95"]
    check("the interval holds the point", lo <= a["auroc_delta"]["value"] <= hi)
    print(f"{9 - len(fails)}/9 passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
