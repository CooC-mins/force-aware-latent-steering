#!/bin/bash
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/admitgate_ablation
P15_DIR=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_p15_system_compare
cd "$HERE"
echo "WAIT_P15" > CHAIN_STATE.txt
while [ ! -f "$P15_DIR/PIPELINE_EXIT_CODE" ]; do
  sleep 30
done
sleep 10
HM=$(date '+%H%M')
# 00:50 及之前（含跨午夜前 20:00-23:59 的早段判断）视为安全窗口充足
HH=$((10#${HM:0:2})); MM=$((10#${HM:2:2})); SECS=$((HH*3600+MM*60))
CUTOFF=$((50*60))   # 00:50
if [ "$SECS" -le "$CUTOFF" ]; then
  echo "AUTO_RUN_STARTED" > CHAIN_STATE.txt
  bash run_admitgate_now.sh
  echo "AUTO_RUN_FINISHED rc=$?" > CHAIN_STATE.txt
else
  echo "DEFERRED_SAFE_WINDOW at $(date '+%F %T') (now HM=$HM > 0050)" > CHAIN_STATE.txt
fi
echo "done" > CHAIN_DONE.tmp && mv CHAIN_DONE.tmp CHAIN_DONE
