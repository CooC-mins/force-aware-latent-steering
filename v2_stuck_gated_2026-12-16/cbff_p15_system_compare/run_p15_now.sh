#!/bin/bash
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_p15_system_compare
PY=/data/miniconda/envs/dsrl/bin/python
cd "$HERE"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "SMOKE" > STAGE.txt
$PY -u eval_cbf_p15.py --smoke > smoke_gpu.log 2>&1
if [ $? -ne 0 ] || ! grep -q "CBF_SMOKE_PASS" smoke_gpu.log; then
  echo "SMOKE_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi
echo "FORMAL" > STAGE.txt
$PY -u eval_cbf_p15.py > pipeline.log 2>&1
RC=$?
if [ "$RC" -eq 0 ] && grep -q "CBF_CMP_RUN_DONE" pipeline.log; then
  echo "ANALYZE" > STAGE.txt
  $PY -u analyze_cbf_p15.py >> pipeline.log 2>&1
  AN=$?
  echo "PIPELINE_EXIT=$AN" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  echo "DONE" > STAGE.txt
  exit $AN
fi
echo "PIPELINE_EXIT=$RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
exit $RC
