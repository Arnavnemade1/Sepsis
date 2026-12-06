#!/bin/bash
# YAIB's GRU (published eICU values) on full eICU through backend.ml.scripts.yaib_dl_baseline,
# ram_cache off. MODE=probe: repetition 0 fold 0 only; MODE=full: all 25. Rows stay in the lake;
# aggregates and resource numbers go to /srv/aegis/yaib-gru-$MODE.
set -uo pipefail
MODE=${MODE:-probe}; HOURS=${HOURS:-12}
SRC=/srv/aegis/sepsis-yaib-gru-1
O=/srv/aegis/yaib-gru-$MODE; LOGS=/srv/lake/yaib-work/yaib-logs-gru-$MODE
mkdir -p -m 700 $O $LOGS
step() { echo "$(date -u +%FT%TZ) $*" >> $O/steps.log; }
HP=(train_common.ram_cache=False)
[ "$MODE" = probe ] && HP+=(execute_repeated_cv.cv_repetitions_to_train=1 execute_repeated_cv.cv_folds_to_train=1)
step "start GRU $MODE (driver yaib_dl_baseline, $(sha256sum $SRC/backend/ml/scripts/yaib_dl_baseline.py | cut -c1-12))"
( peak=0; swap=0
  while sleep 30; do
    m=$(docker stats --no-stream --format '{{.MemUsage}}' yaib-gru-$MODE 2>/dev/null | awk '{print $1}') || true
    [ -z "$m" ] && continue
    mb=$(python3 -c 'import sys; v=sys.argv[1]; print(int(float(v[:-3]) * (1024 if v.endswith("GiB") else 1)))' "$m" 2>/dev/null || echo 0)
    s=$(free -m | awk '/^Swap/ {print $3}')
    [ "$mb" -gt "$peak" ] && peak=$mb; [ "$s" -gt "$swap" ] && swap=$s
    echo "{\"peak_container_mb\": $peak, \"peak_host_swap_mb\": $swap}" > $O/resources.json
  done ) &
SAMPLER=$!
t0=$(date +%s)
docker run --name yaib-gru-$MODE --rm --network none --user 0 --memory 7g --memory-swap 30g --cpus 2 --pids-limit 512 \
  --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/src --env WANDB_MODE=disabled --env OMP_NUM_THREADS=2 --env MKL_NUM_THREADS=2 \
  -v /srv/lake/yaib-cohorts:/cohorts:ro -v $LOGS:/logs:rw -v $SRC:/src:ro -v $O:/output:rw \
  -v $SRC/backend/ml/yaib/gin/GRU_eicu_published.gin:/yaib/configs/prediction_models/GRU_published.gin:ro \
  --entrypoint sh yaib:af9a5b3 -c 'umask 077; exec "$@" > /output/private-run.log 2>&1' gru \
  timeout --signal=TERM --kill-after=30s ${HOURS}h \
  python -m backend.ml.scripts.yaib_dl_baseline train -d /cohorts/sepsis/eicu -n eicu \
    -t BinaryClassification -tn Sepsis -m GRU_published --seed 1234 -l /logs -hp "${HP[@]}"
rc=$?
kill $SAMPLER 2>/dev/null
runs=$(find $LOGS -name pred_indicators.csv | wc -l)
for f in $(find $LOGS -name dl_predictions.json | sort); do d=$(dirname $f); echo "{\"run\": \"$(echo $d | grep -oE 'repetition_[0-9]+/fold_[0-9]+')\", \"dl\": $(cat $f | tr -d '\n '), \"test\": $(cat $d/test_metrics.json | tr -d '\n '), \"durations\": $(cat $d/durations.json 2>/dev/null | tr -d '\n ' || echo null)}"; done > $O/runs.jsonl
step "exit $rc after $(( $(date +%s) - t0 ))s; runs with predictions: $runs; $(cat $O/resources.json 2>/dev/null)"
exit $rc
