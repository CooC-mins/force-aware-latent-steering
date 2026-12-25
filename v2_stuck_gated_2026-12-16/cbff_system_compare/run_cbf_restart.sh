#!/bin/bash
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_system_compare
PY=/data/miniconda/envs/dsrl/bin/python
cd "$HERE"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "[restart] $(date '+%F %T') running post-fix smoke..."
$PY -u eval_cbf_compare.py --smoke > smoke_gpu_restart.log 2>&1
RC=$?
if [ "$RC" -ne 0 ] || ! grep -q "CBF_SMOKE_PASS" smoke_gpu_restart.log; then
  echo "SMOKE_FAIL rc=$RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi
echo "[restart] $(date '+%F %T') smoke PASS; starting formal..."
$PY -u eval_cbf_compare.py > pipeline.log 2>&1
RUN_RC=$?
if [ "$RUN_RC" -eq 0 ]; then
  $PY -u analyze_cbf_compare.py >> pipeline.log 2>&1
  AN_RC=$?
  echo "PIPELINE_EXIT=$AN_RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit $AN_RC
else
  echo "PIPELINE_EXIT=$RUN_RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit $RUN_RC
fi
