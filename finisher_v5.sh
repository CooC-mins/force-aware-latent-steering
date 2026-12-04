#!/bin/bash
# v5 自动收尾看门狗：等 pilot_v5_run.py 结束 → 跑分析 → commit+push+tag。
# 用途：5:00 关机前无需人工值守完成归档。幂等，失败重试安全。
set -u
cd /data/coding/dsrl
LOG=steering_pilot_v5_2026-12-04/finisher.log
PY=/data/miniconda/envs/dsrl/bin/python

echo "[finisher] start $(date +%F_%T)" >> "$LOG"
# 等训练进程退出（pgrep 匹配脚本名；每 60s 轮询）
while pgrep -f "steering/pilot_v5_run.py" > /dev/null 2>&1; do
    sleep 60
done
echo "[finisher] run process exited $(date +%F_%T)" >> "$LOG"
sleep 5   # 等文件落盘

"$PY" steering/pilot_v5_analysis.py >> "$LOG" 2>&1
RC=$?
echo "[finisher] analysis rc=$RC" >> "$LOG"

git add steering/pilot_v5_analysis.py steering_pilot_v5_summary.md steering_pilot_v5_2026-12-04 >> "$LOG" 2>&1
git commit -m "Pilot v5 归档（自动收尾）：EMA β=0.5 单变量结果 + checksums" >> "$LOG" 2>&1
git push origin steering-mvp >> "$LOG" 2>&1
git tag -f pilot-v5-archive >> "$LOG" 2>&1
git push -f origin pilot-v5-archive >> "$LOG" 2>&1
echo "[finisher] done rc_push=$? $(date +%F_%T)" >> "$LOG"
