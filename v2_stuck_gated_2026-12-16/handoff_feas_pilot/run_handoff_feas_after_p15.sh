#!/bin/bash
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/handoff_feas_pilot
P15_DIR=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_p15_system_compare
cd "$HERE"
echo "WAIT_P15" > CHAIN_STATE.txt
while [ ! -f "$P15_DIR/PIPELINE_EXIT_CODE" ]; do
  sleep 20
done
sleep 8
HM=$(date '+%H%M')
HH=$((10#${HM:0:2})); MM=$((10#${HM:2:2})); SECS=$((HH*3600+MM*60))
CUTOFF=$((1*3600+20*60))   # 01:20 安全截止
if [ "$SECS" -le "$CUTOFF" ]; then
  echo "AUTO_RUN_STARTED at $(date '+%F %T')" > CHAIN_STATE.txt
  bash run_handoff_feas_now.sh
  echo "AUTO_RUN_FINISHED rc=$? at $(date '+%F %T')" > CHAIN_STATE.txt
else
  echo "DEFERRED_SAFE_WINDOW at $(date '+%F %T') (HM=$HM > 0120)" > CHAIN_STATE.txt
fi
echo "done" > CHAIN_DONE.tmp && mv CHAIN_DONE.tmp CHAIN_DONE
