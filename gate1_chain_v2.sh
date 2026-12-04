#!/bin/bash
# Gate1 v2 自动链：jobs 生成 → PhaseA → PhaseB → 诊断汇总 → 校验清单 → 停。只评估，不训练。
cd /data/coding/dsrl
PY=/data/miniconda/envs/dsrl/bin/python
LOG=logs/gate1_chain_v2.log
echo "[chain] start $(date '+%F %T')" >> "$LOG"
$PY make_gate1_jobs.py >> "$LOG" 2>&1
echo "[phaseA] start $(date '+%F %T')" >> "$LOG"
GATE1_JOBS=gate1_2026-12-03/jobs_phaseA.json $PY gate1_pilot_v2.py >> logs/gate1_pilot_v2.log 2>&1
echo "[phaseA] rc=$? $(date '+%F %T')" >> "$LOG"
echo "[phaseB] start $(date '+%F %T')" >> "$LOG"
GATE1_JOBS=gate1_2026-12-03/jobs_phaseB.json $PY gate1_pilot_v2.py >> logs/gate1_pilot_v2.log 2>&1
echo "[phaseB] rc=$? $(date '+%F %T')" >> "$LOG"
$PY gate1_diagnostic.py >> "$LOG" 2>&1
echo "[diag] rc=$? $(date '+%F %T')" >> "$LOG"
(cd gate1_2026-12-03 && find . -type f ! -name checksums_v2.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums_v2.sha256)
echo "[chain] ALL DONE $(date '+%F %T')" >> "$LOG"
