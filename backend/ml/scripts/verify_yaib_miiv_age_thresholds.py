"""Checks ``yaib_miiv_age_thresholds`` on synthetic runs with a planted age gap.

python -m backend.ml.scripts.verify_yaib_miiv_age_thresholds
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from backend.ml.scripts import yaib_miiv_age_thresholds as A


def _world(seed: int = 3, n: int = 6000, reps: int = 2, runs: int = 2):
    """Four age bands; 80+ never-septic stays score higher (more false alarms), 80+ septic ones lower.
    18-44 has 5 septic stays only, under the reporting floor."""
    rng = np.random.default_rng(seed)
    ids = np.arange(50_000, 50_000 + n)
    u = np.arange(n) / n
    age = np.where(u < 0.15, "18-44", np.where(u < 0.5, "45-64", np.where(u < 0.8, "65-79", "80+")))
    septic = rng.random(n) < 0.15
    young = np.flatnonzero(age == "18-44")
    septic[young] = False
    septic[young[:5]] = True
    t = pd.DataFrame({"age": age, "abx_h": np.where(rng.random(n) < 0.6, rng.uniform(0.5, 10, n), np.nan)},
                     index=pd.Index(ids, name="stay_id"))
    old = age == "80+"
    by_rep = {}
    for r in range(reps):
        frames = []
        for k in range(runs):
            g = np.random.default_rng(seed * 100 + r * 10 + k)
            hours = 12
            sid = np.repeat(ids, hours)
            hour = np.tile(np.arange(hours), n)
            s = np.repeat(septic, hours)
            o = np.repeat(old, hours)
            logit = -2.0 + 1.6 * s * (hour >= 6) + 0.9 * o * ~s - 0.6 * o * s + g.normal(0, 1, len(sid))
            frames.append(pd.DataFrame({"stay_id": sid, "hour": hour, "label_ours": (s & (hour >= 6)).astype(int),
                                        "p_ours": 1 / (1 + np.exp(-logit))}))
        by_rep[r] = frames
    return by_rep, t


def main() -> int:
    fails = []

    def check(name, ok):
        print(f"{'PASS' if ok else 'FAIL'} {name}")
        if not ok:
            fails.append(name)

    ids = np.arange(1000, 5000)
    h = A.half_of(ids)
    check("the split is the registered sha256 rule",
          all(h[i] == int(hashlib.sha256(str(int(ids[i])).encode()).hexdigest(), 16) % 2 for i in (0, 17, 3999)))
    check("the split is near half and half", 0.47 < h.mean() < 0.53)

    s = np.arange(100, dtype=float)
    check("a 15% line on 100 even scores leaves 15 above it", (s > A.wthreshold(s, np.ones(100), 0.15)).sum() == 15)
    w = np.random.default_rng(1).integers(0, 4, 100).astype(float)
    t = A.wthreshold(s, w, 0.15)
    above, at_or_above = w[s > t].sum() / w.sum(), w[s >= t].sum() / w.sum()
    check("a weighted line is the smallest that keeps the weighted share at or under the target",
          above <= 0.15 < at_or_above)

    by_rep, st = _world()
    f0 = by_rep[0][0]
    stays = np.unique(f0["stay_id"].to_numpy())
    abx = st.loc[stays, "abx_h"].to_numpy(dtype=float)
    sep, top, top_pre = A.stay_scores(f0, stays, abx)
    early = np.flatnonzero(abx < 1.0)
    check("a stay treated before its first hour ends can't be caught before antibiotics",
          len(early) > 0 and np.all(np.isneginf(top_pre[early])))
    band = st.loc[stays, "age"].map({b: i for i, b in enumerate(A.BANDS)}).to_numpy()
    half = A.half_of(stays)
    lines = A.RunLines(sep, top, top_pre, band, half, len(A.BANDS)).lines(np.ones(len(stays)))[0]
    top2 = top.copy()
    top2[half == 1] *= 0.3
    lines2 = A.RunLines(sep, top2, top_pre, band, half, len(A.BANDS)).lines(np.ones(len(stays)))[0]
    check("lines fitted on one half ignore the other half's scores", np.array_equal(lines[:, 0, :], lines2[:, 0, :]))

    res = A.analyse(by_rep, st, n_boot=200, seed=0)
    cell = {(c["rule"], c["group"]): c for c in res["cells"]}
    g_all = cell[("global", "all")]
    check("the cross-fitted global line sits near the 15% budget", abs(g_all["false_alarm"]["value"] - 0.15) < 0.015)
    lo, hi = g_all["false_alarm"]["ci95"]
    check("the interval holds the point", lo <= g_all["false_alarm"]["value"] <= hi)
    check("the reference is the largest band", res["reference"] == "45-64")
    g80 = cell[("global", "80+")]
    check("under one line the planted 80+ false-alarm gap is flagged",
          g80["false_alarm_minus_reference"]["flagged"] and g80["false_alarm_minus_reference"]["value"] > 0.05)
    check("under one line the planted 80+ sensitivity gap is flagged",
          g80["sensitivity_minus_reference"]["flagged"] and g80["sensitivity_minus_reference"]["value"] < 0)
    b80 = cell[("equal_false_alarms", "80+")]
    check("equal false alarms brings 80+ to the budget", abs(b80["false_alarm"]["value"] - 0.15) < 0.015)
    check("and costs 80+ sensitivity, as registered", b80["sensitivity_minus_global"]["value"] < 0
          and b80["sensitivity_minus_global"]["flagged"])
    c80 = cell[("equal_sensitivity", "80+")]
    check("equal sensitivity closes the 80+ sensitivity gap",
          abs(c80["sensitivity_minus_reference"]["value"]) < 0.03)
    check("and costs 80+ false alarms", c80["false_alarm_minus_global"]["value"] > 0)
    crit = res["criteria"]
    check("criteria B1, B2 and C1 pass where the rules work", crit["B1"]["passed"] and crit["B2"]["passed"]
          and crit["C1"]["passed"])
    y = cell[("global", "18-44")]
    check("a band under 11 septic stays gets no metrics", y["septic_stays"] is None and "false_alarm" not in y)
    check("a band too small to fit its own sensitivity line falls back to the global line", res["fallbacks"] > 0)
    check("caught before antibiotics never exceeds sensitivity",
          all(c["caught_before_abx"]["value"] <= c["sensitivity"]["value"] + 1e-12
              for c in res["cells"] if "sensitivity" in c))
    again = A.analyse(by_rep, st, n_boot=200, seed=0)
    check("a rerun with the same seed gives the same answer", again == res)

    print(f"{'ALL PASS' if not fails else f'{len(fails)} FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
