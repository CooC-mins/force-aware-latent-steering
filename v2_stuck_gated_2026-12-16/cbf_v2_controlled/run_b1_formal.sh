#!/bin/bash
# B1 正式流水线：仅在 PREREG_CBF_V2_B1.md 已 chmod 444 冻结、GPU 冒烟通过、b1_penalty_frozen.json 已产出后启动。
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbf_v2_controlled
PY=/data/miniconda/envs/dsrl/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$HERE"
if [ -f b1_analysis.json ]; then
  echo "already analyzed; refuse duplicate run" >&2
  exit 0
fi
{
  $PY test_cv2_unit.py && $PY analyze_cbf_v2_b1.py --self-test
} > unit_test_formal.log 2>&1
if [ $? -ne 0 ]; then
  echo "UNIT_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  echo "UNIT_FAIL" > STAGE.txt
  exit 1
fi

echo "TRAIN_FORMAL" > STAGE.txt
if [ ! -f b1_train_done.json ]; then
  $PY -u train_cbf_v2_warm.py > train_formal.log 2>&1
  RC=$?
  if [ "$RC" -ne 0 ] || [ ! -f b1_train_done.json ] || ! grep -q "B1_TRAIN_DONE" train_formal.log; then
    echo "TRAIN_FAIL" > STAGE.txt
    echo "PIPELINE_EXIT=$RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
    exit $RC
  fi
fi

echo "EVAL_FORMAL" > STAGE.txt
$PY -u eval_cbf_v2_b1.py > pipeline.log 2>&1
RC=$?
if [ "$RC" -ne 0 ] || ! grep -q "B1_RUN_DONE" pipeline.log; then
  echo "EVAL_FAIL" > STAGE.txt
  echo "PIPELINE_EXIT=$RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit $RC
fi

echo "ANALYZE" > STAGE.txt
$PY -u analyze_cbf_v2_b1.py >> pipeline.log 2>&1
AN=$?
echo "PIPELINE_EXIT=$AN" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
if [ "$AN" -eq 0 ]; then echo "DONE" > STAGE.txt; else echo "ANALYZE_FAIL" > STAGE.txt; fi
exit $AN
