#!/bin/bash
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/handoff_recgate_pilot
PY=/data/miniconda/envs/dsrl/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$HERE"
if [ -f recgate_feas_analysis.json ]; then
  echo "already analyzed; refuse duplicate run" >&2
  exit 0
fi
{
  $PY test_recgate_unit.py
  $PY analyze_recgate.py --self-test
} > unit_test_run.log 2>&1
if [ $? -ne 0 ]; then
  echo "UNIT_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi
echo "SMOKE" > STAGE.txt
$PY -u eval_recgate.py --smoke > smoke_gpu.log 2>&1
if [ $? -ne 0 ] || ! grep -q "RECGATE_SMOKE_PASS" smoke_gpu.log; then
  echo "SMOKE_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi
echo "FORMAL" > STAGE.txt
$PY -u eval_recgate.py > pipeline.log 2>&1
RC=$?
if [ "$RC" -eq 0 ] && grep -q "RECGATE_RUN_DONE" pipeline.log; then
  echo "ANALYZE" > STAGE.txt
  $PY -u analyze_recgate.py >> pipeline.log 2>&1
  AN=$?
  echo "PIPELINE_EXIT=$AN" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  echo "DONE" > STAGE.txt
  exit $AN
fi
echo "PIPELINE_EXIT=$RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
exit $RC
