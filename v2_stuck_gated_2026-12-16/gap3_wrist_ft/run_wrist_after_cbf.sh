#!/bin/bash
# Gap 3 自动接力链：等 CBF 原子退出文件 -> W1 冒烟 -> W1 采集 -> W2 CPU 冻结模型 -> W3 冒烟 -> 冻结记录 -> W3 闭环 -> W4 统计
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/gap3_wrist_ft
CBF_DIR=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbff_system_compare
PY=/data/miniconda/envs/dsrl/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$HERE"

echo "WAIT_CBF" > STAGE.txt
echo "[wrist-chain] $(date '+%F %T') waiting for CBF PIPELINE_EXIT_CODE file..."
while [ ! -f "$CBF_DIR/PIPELINE_EXIT_CODE" ]; do
  sleep 30
done
sleep 15  # 确保 CBF 进程退出并释放显存

echo "[wrist-chain] $(date '+%F %T') CBF exit file seen: $(cat $CBF_DIR/PIPELINE_EXIT_CODE)"
echo "UNIT_TESTS" > STAGE.txt
{
  $PY test_wrist_sensor_model.py
  $PY test_wrist_exp_unit.py
  $PY analyze_wrist_ablation.py --self-test
} > unit_test_run.log 2>&1
if [ $? -ne 0 ]; then
  echo "UNIT_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi

echo "W1_SMOKE" > STAGE.txt
$PY -u collect_wrist_train.py --smoke > smoke_w1.log 2>&1
if [ $? -ne 0 ] || ! grep -q "W1_SMOKE_PASS" smoke_w1.log; then
  echo "W1_SMOKE_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi

echo "W1_FORMAL" > STAGE.txt
$PY -u collect_wrist_train.py > w1_collect.log 2>&1
if [ $? -ne 0 ] || ! grep -q "W1_TRAIN_COLLECT_DONE" w1_collect.log; then
  echo "W1_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi

echo "W2_TRAIN" > STAGE.txt
$PY -u train_wrist_clfs.py > w2_train.log 2>&1
if [ $? -ne 0 ] || ! grep -q "W2_FROZEN_DONE" w2_train.log; then
  echo "W2_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi

echo "W3_SMOKE" > STAGE.txt
$PY -u eval_wrist_ablation.py --smoke > smoke_w3.log 2>&1
if [ $? -ne 0 ] || ! grep -q "WRIST_SMOKE_PASS" smoke_w3.log; then
  echo "W3_SMOKE_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi

# 正式闭环前冻结模型与冒烟记录（独立文件，绝不改 PREREG）
{
  echo "# Gap 3 冒烟与冻结模型记录（W3 正式数据开始前生成）"
  echo ""
  echo "- 生成时间：$(date '+%F %T %z')"
  echo "- 单测日志：\`unit_test_run.log\`（全部 PASS）"
  echo "- W1 训练采集冒烟：\`smoke_w1.log\`（W1_SMOKE_PASS）"
  echo "- W3 闭环冒烟（真实冻结模型，含强制标记分支）：\`smoke_w3.log\`（WRIST_SMOKE_PASS）"
  echo ""
  echo "## W2 冻结模型参数（sha256 前16）"
  $PY - <<'PYEOF'
import json
c = json.load(open("wrist_r2_config.json"))
for k in ["K", "reg", "tau", "selection_tier", "wrist_clf_sha256_16", "affine_calib_sha256_16", "prereg_sha256_16", "created"]:
    print(f"- `{k}`：`{c[k]}`")
PYEOF
} > SMOKE_AND_LAUNCH_RECORD.md

echo "W3_FORMAL" > STAGE.txt
$PY -u eval_wrist_ablation.py > w3_eval.log 2>&1
if [ $? -ne 0 ] || ! grep -q "W3_EVAL_RUN_DONE" w3_eval.log; then
  echo "W3_FAIL" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
  exit 1
fi

echo "W4_ANALYZE" > STAGE.txt
$PY -u analyze_wrist_ablation.py > w4_analyze.log 2>&1
AN_RC=$?
echo "PIPELINE_EXIT=$AN_RC" > PIPELINE_EXIT_CODE.tmp && mv PIPELINE_EXIT_CODE.tmp PIPELINE_EXIT_CODE
echo "DONE" > STAGE.txt
exit $AN_RC
