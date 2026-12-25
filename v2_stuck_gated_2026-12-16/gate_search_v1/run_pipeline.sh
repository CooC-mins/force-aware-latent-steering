#!/usr/bin/env bash
# GateSearch v1 预注册端到端自动流水线：训练段采集 -> CPU OOF 分类器 -> 验证段冻结评测 -> 配对分析
set -euo pipefail
DIR="/data/coding/dsrl/v2_stuck_gated_2026-12-16/gate_search_v1"
PY="/data/miniconda/envs/dsrl/bin/python"
cd /data/coding/dsrl

echo "[PIPELINE] step 1/4 start collect $(date '+%F %T')"
"$PY" "$DIR/collect_gate_data.py" --seed0 760000 --n 500
echo "[PIPELINE] step 1 done $(date '+%F %T')"

echo "[PIPELINE] step 2/4 start train_gate_clf (CPU only, training data only) $(date '+%F %T')"
"$PY" "$DIR/train_gate_clf.py"
test -f "$DIR/clf_config.json"
echo "[PIPELINE] step 2 done $(date '+%F %T')"

echo "[PIPELINE] step 3/4 start frozen dev eval 79500-79599 n=100 $(date '+%F %T')"
"$PY" "$DIR/eval_gate_search.py" --seed0 79500 --n 100
echo "[PIPELINE] step 3 done $(date '+%F %T')"

echo "[PIPELINE] step 4/4 analyze $(date '+%F %T')"
"$PY" "$DIR/analyze_gate_search.py"
touch "$DIR/PIPELINE_DONE"
echo "[PIPELINE] ALL DONE $(date '+%F %T')"
