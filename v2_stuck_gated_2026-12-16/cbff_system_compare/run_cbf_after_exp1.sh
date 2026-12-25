#!/bin/bash
# 接力运行 CBF 三系统对照：等实验①释放 GPU -> 训练段 GPU 冒烟 -> 冒烟通过才跑正式与统计。
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_system_compare
EXP1=/data/coding/dsrl/v2_stuck_gated_2026-12-16/gap2_offset_gen
PY=/data/miniconda/envs/dsrl/bin/python

cd "$HERE"
echo "[chain] $(date '+%F %T') waiting for Exp1 completion..."
for _ in $(seq 1 720); do
  if [ -f "$EXP1/PIPELINE_EXIT_CODE" ] && ! pgrep -f "eval_offset_gen.py" >/dev/null 2>&1; then
    break
  fi
  sleep 30
done
sleep 5
echo "[chain] $(date '+%F %T') Exp1 exit code file: $(cat $EXP1/PIPELINE_EXIT_CODE 2>/dev/null || echo MISSING)"

export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "[chain] running GPU smoke..."
$PY -u eval_cbf_compare.py --smoke > smoke_gpu.log 2>&1
SMOKE_RC=$?
if [ "$SMOKE_RC" -ne 0 ] || ! grep -q "CBF_SMOKE_PASS" smoke_gpu.log; then
  echo "SMOKE_FAIL rc=$SMOKE_RC at $(date '+%F %T')" > PIPELINE_EXIT_CODE
  echo "[chain] smoke failed, refuse formal run" >> smoke_gpu.log
  exit 1
fi
echo "[chain] $(date '+%F %T') smoke PASS; starting formal CBF comparison..."

$PY -u eval_cbf_compare.py > pipeline.log 2>&1
RUN_RC=$?
if [ "$RUN_RC" -eq 0 ]; then
  $PY -u analyze_cbf_compare.py >> pipeline.log 2>&1
  AN_RC=$?
  echo "PIPELINE_EXIT=$AN_RC" > PIPELINE_EXIT_CODE
  exit $AN_RC
else
  echo "PIPELINE_EXIT=$RUN_RC" > PIPELINE_EXIT_CODE
  exit $RUN_RC
fi
