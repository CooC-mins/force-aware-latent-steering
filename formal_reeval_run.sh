#!/bin/bash
# 正式重评驱动：评估 → 汇总。tmux 内运行，stdout/stderr 全量 tee 到日志。
cd /data/coding/dsrl
PY=/data/miniconda/envs/dsrl/bin/python
echo "[driver] start $(date '+%F %T')"
$PY formal_reeval.py
rc1=$?
echo "[driver] eval rc=$rc1 $(date '+%F %T')"
if [ $rc1 -eq 0 ]; then
  $PY formal_reeval_summarize.py
  echo "[driver] summarize rc=$? $(date '+%F %T')"
else
  echo "[driver] eval 未正常结束（rc=$rc1），跳过汇总；可断点续评后重跑本脚本"
fi
echo "[driver] ALL DONE $(date '+%F %T')"
