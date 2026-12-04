#!/bin/bash
# Gate1 自动链：calibration 结束 → 校验紧条件 → pilot → 汇总+图 → 校验清单 → 停。
# 只含评估，无任何训练。紧条件缺失时不启动 pilot，等人工处理。
cd /data/coding/dsrl
PY=/data/miniconda/envs/dsrl/bin/python
LOG=logs/gate1_chain.log
echo "[chain] watcher start $(date '+%F %T')" >> "$LOG"
while tmux has-session -t gate1_calib 2>/dev/null; do sleep 60; done
echo "[chain] calibration 会话结束 $(date '+%F %T')" >> "$LOG"
TIGHT=$($PY -c "import json; c=json.load(open('gate1_2026-12-03/calibration.json')); print(c.get('tight_condition') or '')" 2>/dev/null)
if [ -z "$TIGHT" ]; then
  echo "[chain] 未找到紧条件，pilot 不启动，等人工处理" >> "$LOG"
  exit 1
fi
echo "[chain] 紧条件=$TIGHT，启动 pilot $(date '+%F %T')" >> "$LOG"
tmux new-session -d -s gate1_pilot "$PY gate1_pilot.py 2>&1 | tee logs/gate1_pilot.log"
while tmux has-session -t gate1_pilot 2>/dev/null; do sleep 120; done
echo "[chain] pilot 结束，运行汇总 $(date '+%F %T')" >> "$LOG"
$PY gate1_summarize.py >> "$LOG" 2>&1
echo "[chain] summarize rc=$? $(date '+%F %T')" >> "$LOG"
(cd gate1_2026-12-03 && find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums.sha256)
echo "[chain] ALL DONE $(date '+%F %T')" >> "$LOG"
