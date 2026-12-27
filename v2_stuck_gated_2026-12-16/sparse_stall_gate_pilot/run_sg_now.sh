#!/bin/bash
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot
PY=/data/miniconda/envs/dsrl/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$HERE"
if [ -f sg_analysis.json ]; then
  echo "already analyzed; refuse duplicate run" >&2
  exit 0
fi
{
  $PY test_sg_unit.py && $PY analyze_sg_handoff.py --self-test
} > unit_test_run.log 2>&1
if [ $? -ne 0 ]; then
  echo "UNIT_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  echo "UNIT_FAIL" > STAGE.txt
  exit 1
fi
echo "SMOKE" > STAGE.txt
$PY -u eval_sg_handoff.py --smoke > smoke_gpu.log 2>&1
if [ $? -ne 0 ] || ! grep -q "SG_SMOKE_PASS" smoke_gpu.log; then
  echo "SMOKE_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  echo "SMOKE_FAIL" > STAGE.txt
  exit 1
fi
echo "FORMAL" > STAGE.txt
$PY -u eval_sg_handoff.py > pipeline.log 2>&1
RC=$?
if [ "$RC" -eq 0 ] && grep -q "SG_RUN_DONE" pipeline.log; then
  echo "ANALYZE" > STAGE.txt
  $PY -u analyze_sg_handoff.py >> pipeline.log 2>&1
  AN=$?
  echo "PIPELINE_EXIT=$AN" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  if [ "$AN" -eq 0 ]; then echo "DONE" > STAGE.txt; else echo "ANALYZE_FAIL" > STAGE.txt; fi
  exit $AN
fi
echo "PIPELINE_EXIT=$RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
echo "FORMAL_FAIL" > STAGE.txt
exit $RC
