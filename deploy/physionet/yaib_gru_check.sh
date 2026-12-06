#!/bin/bash
# Gate for backend/ml/scripts/yaib_dl_baseline.py on YAIB's open eICU demo, repetition 0, 5 folds:
# per run, the AUROC recomputed from the saved rows YAIB scored must equal YAIB's logged test AUC
# (|diff| < 1e-6), and the driver run (ram_cache off) must log the same test AUC as stock YAIB
# (ram_cache on, /srv/lake/yaib-work/gru-cache-check/stock).
set -uo pipefail
SRC=/srv/aegis/sepsis-yaib-gru-1
O=/srv/aegis/yaib-gru-check; W=/srv/lake/yaib-work/gru-check
rm -rf $W; mkdir -p -m 700 $O $W
docker run --rm --network none --user 0 --memory 6g --cpus 2 --pids-limit 512 \
  --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/src --env WANDB_MODE=disabled --env OMP_NUM_THREADS=2 --env MKL_NUM_THREADS=2 \
  -v $SRC:/src:ro -v $W:/logs:rw -v $SRC/backend/ml/yaib/gin/GRU_eicu_published.gin:/yaib/configs/prediction_models/GRU_published.gin:ro \
  --entrypoint python yaib:af9a5b3 -m backend.ml.scripts.yaib_dl_baseline train -d demo_data/sepsis/eicu_demo -n eicu_demo \
  -t BinaryClassification -tn Sepsis -m GRU_published --seed 1234 -l /logs \
  -hp execute_repeated_cv.cv_repetitions_to_train=1 train_common.ram_cache=False > $W/run.log 2>&1
rc=$?
python3 - "$W" /srv/lake/yaib-work/gru-cache-check/stock "$rc" > $O/verdict.json <<'PY'
import json, glob, os, sys, re
w, stock, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
def runs(root):
    out = {}
    for f in glob.glob(os.path.join(root, "**/test_metrics.json"), recursive=True):
        m = re.search(r"(repetition_\d+/fold_\d+)", f); out[m.group(1)] = os.path.dirname(f)
    return out
a, b = runs(w), runs(stock)
res = {}; ok = rc == 0 and len(a) == 5
for k, d in sorted(a.items()):
    auc = json.load(open(os.path.join(d, "test_metrics.json")))["AUC"]
    info = json.load(open(os.path.join(d, "dl_predictions.json"))) if os.path.exists(os.path.join(d, "dl_predictions.json")) else {}
    sauc = json.load(open(os.path.join(b[k], "test_metrics.json")))["AUC"] if k in b else None
    r = {"yaib_auc": auc, "recomputed": info.get("auroc_yaib_rows"), "all_rows": info.get("auroc_all_rows"),
         "stock_cache_on_auc": sauc, "hours": info.get("hours"), "hours_yaib": info.get("hours_scored_by_yaib"),
         "stays_scored_here": info.get("stays_scored_here")}
    r["ok"] = (r["recomputed"] is not None and abs(r["recomputed"] - auc) < 1e-6 and sauc is not None and abs(sauc - auc) < 1e-9)
    ok = ok and r["ok"]; res[k] = r
print(json.dumps({"exit": rc, "runs": len(a), "verdict": "PASS" if ok else "FAIL", "per_run": res}, indent=1))
PY
