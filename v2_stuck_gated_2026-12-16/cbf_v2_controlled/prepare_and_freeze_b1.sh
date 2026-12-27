#!/bin/bash
# B1 冻结前准备链（独立守护脚本，本身不在 PREREG 代码 sha 表内，绝不修改任何已审定代码文件）：
# 1) 等 SG 正式 DONE + PIPELINE_EXIT=0 + 仿真进程退出（超时 4h 则报 PREP_FAIL）
# 2) 预检（纯 baseline 训练段力标定） -> 训练冒烟 -> 评测冒烟（任一失败写 PREP_FAIL 退出，绝不动正式文件）
# 3) 机械替换 __PEN_* 占位符 -> verify_freeze_ready 正式模式 -> chmod 444 冻结 PREREG -> 子 shell nohup 启动 run_b1_formal.sh
set -u
HERE=/data/coding/dsrl/v2_stuck_gated_2026-12-16/cbf_v2_controlled
SGDIR=/data/coding/dsrl/v2_stuck_gated_2026-12-16/sparse_stall_gate_pilot
PY=/data/miniconda/envs/dsrl/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$HERE"
echo "PREPARING" > PREP_STATE.txt

fail() {
  local msg="$1"
  echo "$msg" > PREP_FAIL.txt
  echo "PREP_FAIL" > PREP_STATE.txt
  echo "PREP_FAIL: $msg" >&2
  exit 1
}

# 1) 等待 SG 完成（最长 4 小时）
WAIT_S=0
while true; do
  if [ -f "$SGDIR/PIPELINE_EXIT_CODE" ] && [ -f "$SGDIR/sg_analysis.json" ]; then
    ST=$(cat "$SGDIR/STAGE.txt" 2>/dev/null || echo "")
    EX=$(cat "$SGDIR/PIPELINE_EXIT_CODE" 2>/dev/null || echo "")
    if [ "$ST" = "DONE" ] && [ "$EX" = "PIPELINE_EXIT=0" ]; then
      # 确认 SG 评测/分析进程已退出
      if ! ps -eo args | grep -E "[e]val_sg_handoff\.py|[a]nalyze_sg_handoff\.py" >/dev/null 2>&1; then
        break
      fi
    fi
  fi
  if [ -f "$SGDIR/STAGE.txt" ]; then
    ST=$(cat "$SGDIR/STAGE.txt" 2>/dev/null || echo "")
    case "$ST" in
      SMOKE_FAIL|UNIT_FAIL|FORMAL_FAIL|ANALYZE_FAIL) fail "SG failed with STAGE=$ST; stop B1 chain safely" ;;
    esac
  fi
  if [ "$WAIT_S" -ge 14400 ]; then
    fail "timeout waiting for SG completion after 4h"
  fi
  sleep 30
  WAIT_S=$((WAIT_S + 30))
done

echo "WAITED_S=$WAIT_S" >> PREP_STATE.txt
sleep 10

# 2a) 预检（baseline only，0 正式种子，append-only 输出）
$PY -u precheck_baseline_force.py > precheck_gpu.log 2>&1
RC=$?
if [ "$RC" -ne 0 ] || ! grep -q "B1_PRECHECK_DONE" precheck_gpu.log; then
  fail "precheck failed RC=$RC (see precheck_gpu.log)"
fi
$PY - <<'EOF' || fail "precheck selected_penalty is null"
import json
d=json.load(open("b1_penalty_frozen.json"))
assert str(d.get("status","")).startswith("PRECHECK_PASS_SELECTED_") and d.get("selected_penalty") is not None
EOF

# 2b) 训练 GPU 冒烟
$PY -u train_cbf_v2_warm.py --smoke > smoke_train.log 2>&1
RC=$?
if [ "$RC" -ne 0 ] || ! grep -q "B1_TRAIN_SMOKE_PASS" smoke_train.log; then
  fail "train --smoke failed RC=$RC (see smoke_train.log)"
fi

# 2c) 评测 GPU 冒烟
$PY -u eval_cbf_v2_b1.py --smoke > smoke_eval.log 2>&1
RC=$?
if [ "$RC" -ne 0 ] || ! grep -q "B1_SMOKE_PASS" smoke_eval.log; then
  fail "eval --smoke failed RC=$RC (see smoke_eval.log)"
fi

# 3) 占位符替换前再核对 9 个代码 sha 与 PREREG 草稿一致（确认代码零改动）
$PY verify_freeze_ready.py --draft-check > verify_draft.log 2>&1 || fail "draft verify failed after smoke"

$PY - <<'EOF' || fail "placeholder substitution failed"
import json, hashlib
p = "b1_penalty_frozen.json"
ph = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
d = json.load(open(p))
pen = d["selected_penalty"]
params_line = f"F_TH={pen['F_TH']}, DELTA={pen['DELTA']}, BETA={pen['BETA']}, PEN_CAP={pen['PEN_CAP']}"
rp = "PREREG_CBF_V2_B1.md"
t = open(rp, encoding="utf-8").read()
assert "__PEN_JSON_SHA16__" in t and "__PEN_PARAMS_LINE__" in t
t = t.replace("__PEN_JSON_SHA16__", ph).replace("__PEN_PARAMS_LINE__", params_line)
assert "__PEN_" not in t
open(rp, "w", encoding="utf-8").write(t)
print("SUBSTITUTED", ph, params_line)
EOF

$PY verify_freeze_ready.py > verify_freeze.log 2>&1 || fail "verify_freeze_ready formal check failed"

chmod 444 PREREG_CBF_V2_B1.md || fail "chmod 444 PREREG failed"
$PY verify_freeze_ready.py > verify_after_chmod.log 2>&1 || fail "verify after chmod failed"

{
  echo "FROZEN_AT=$(date '+%F %T')"
  echo "PREREG_SHA16=$(sha256sum PREREG_CBF_V2_B1.md | cut -c1-16)"
  echo "PREREG_MTIME=$(stat -c '%y' PREREG_CBF_V2_B1.md)"
  echo "PREREG_MODE=$(stat -c '%a' PREREG_CBF_V2_B1.md)"
} > prereg_freeze_record.txt

( nohup bash run_b1_formal.sh > runner.log 2>&1 < /dev/null & echo $! > run.pid )
echo "LAUNCHED_FORMAL runner_pid=$(cat run.pid)" >> prereg_freeze_record.txt
echo "FORMAL_LAUNCHED" > PREP_STATE.txt
exit 0
